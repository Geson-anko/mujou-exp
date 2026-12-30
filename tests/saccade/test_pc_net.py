"""Theoretical oracle tests for ``exp.saccade.pc_net`` (5-node local PC-ALM):

1. Float64 BP equivalence oracle (< 1e-10) over multi-step chunks (``L=4`` and
   ``L=1``), with mid-chunk resets and ``N_valid == 0`` steps, under both
   ``RMSProp`` and ``AdamW``, both ``StatefulMinGRUStack`` (``scan`` and
   ``MinGRUTrace``) and ``CausalWindowViT``, plus ``no_pa``.
2. Strict unidirectional stage isolation: changing Stage 3 weights leaves
   Stage 1 & 2 updates bit-identical; changing Stage 2 weights leaves Stage 1
   updates bit-identical.
3. Non-deadbeat async convergence under shuffled node order and ``alpha = 0`` PC
   degeneration for both Stage 2 (``PAEncoderNode``) and Stage 3
   (``WorldModelNode``).
4. Bit-exact ``state_dict`` / ``load_state_dict`` resume across chunk
   boundaries (including ``_b_state``, history rings, ``_committed_time_ns``,
   and ``MinGRUTrace``).
5. ``bf16`` FP32-state invariant and ``compile_model=True`` parity.
"""

import copy
import math
import random
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any, override

import mujou.pc as pc
import pytest
import torch
from mujou.pc.optim import BoundOptimizer
from torch import Tensor

import mujou
from exp.saccade.optim import make_optimizers
from exp.saccade.pa import (
    PA_GRID,
    TOKEN_DIM,
    PAEncoder,
    PAPredictor,
    build_pa,
    draw_spatial_rect_masks,
    draw_spatial_rect_masks_gpu,
)
from exp.saccade.pc_net import (
    STEPS_PER_BATCH,
    BPState,
    SaccadePC,
    bp_chunk_step,
    default_tau,
)
from exp.saccade.vae import PatchVAE, build_vae, merge
from exp.saccade.world_model import (
    ActionPredictor,
    CausalWindowViT,
    SpatialSlotMinGRU,
    StatefulMinGRUStack,
    WorldModel,
    wm_loss,
)


def _build_small_models(
    *,
    backbone: str = "mingru",
    no_pa: bool = False,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
    window: int = 6,
) -> tuple[
    PatchVAE,
    PAEncoder | None,
    PAPredictor | None,
    WorldModel,
    ActionPredictor,
]:
    enc_width = TOKEN_DIM if no_pa else 64
    d_belief = 32
    with torch.random.fork_rng(devices=[]):
        vae = build_vae(seed=seed, width=8).to(dtype)
        if no_pa:
            pa_enc, pa_pred = None, None
        else:
            pa_enc, pa_pred = build_pa(
                seed=seed + 1,
                width=enc_width,
                heads=2,
                depth=2,
                pred_width=32,
                pred_heads=2,
                pred_depth=1,
            )
            pa_enc, pa_pred = pa_enc.to(dtype), pa_pred.to(dtype)

        torch.manual_seed(seed + 2)
        wm: WorldModel
        slot_dim: int | None = None
        mem_grid = 4
        if backbone == "mingru":
            wm = StatefulMinGRUStack(
                d_in_pa=enc_width,
                grid=PA_GRID,
                entry_channels=8,
                d_model=d_belief,
                layers=2,
            ).to(dtype)
        elif backbone == "spatial_slot":
            mem_grid = 2
            slot_dim = 8
            wm = SpatialSlotMinGRU(
                d_in_pa=enc_width,
                grid=PA_GRID,
                entry_channels=8,
                mem_grid=mem_grid,
                d_slot=slot_dim,
                slot_sigma=0.4,
                entry_hidden=16,
                layers=2,
            ).to(dtype)
        elif backbone == "window_vit":
            wm = CausalWindowViT(
                d_in_pa=enc_width,
                grid=PA_GRID,
                entry_channels=8,
                width=48,
                heads=2,
                depth=2,
                d_out=d_belief,
                window=window,
            ).to(dtype)
        else:
            raise ValueError(backbone)

        torch.manual_seed(seed + 3)
        act_pred = ActionPredictor(
            d_belief=d_belief,
            width=32,
            heads=2,
            target_dim=enc_width,
            grid=PA_GRID,
            mem_grid=mem_grid,
            slot_dim=slot_dim,
        ).to(dtype)

    return vae, pa_enc, pa_pred, wm, act_pred


def _make_synthetic_chunks(
    chunk_size: int,
    num_chunks: int,
    *,
    seed: int = 42,
    dtype: torch.dtype = torch.float64,
    s_max: int = 8,
    include_zero_valid_chunk: bool = True,
) -> list[dict[str, Tensor]]:
    """Generate deterministic monocular-like chunks with mid-chunk resets,
    cross-chunk future/past queries, and optional ``N_valid == 0`` chunks."""
    gen = torch.Generator().manual_seed(seed)
    chunks: list[dict[str, Tensor]] = []
    seg_id = -1
    avail_in_seg = 0

    for c_idx in range(num_chunks):
        obs = torch.randint(
            0, 256, (chunk_size, 3, 128, 128), generator=gen, dtype=torch.uint8
        )
        u = torch.rand((chunk_size, 3, 128, 128), generator=gen, dtype=dtype)
        eps = torch.randn((chunk_size, 16, 16, 8), generator=gen, dtype=dtype)
        pa_hidden = draw_spatial_rect_masks(chunk_size, grid=PA_GRID, gen=gen)
        a = torch.rand((chunk_size, 2), generator=gen, dtype=dtype) * 2.0 - 1.0

        reset = torch.zeros(chunk_size, dtype=torch.bool)
        if c_idx == 0:
            reset[0] = True
        elif include_zero_valid_chunk and chunk_size == 1 and c_idx == 2:
            # Explicit mid-stream segment reset on L=1 forcing N_valid == 0.
            reset[0] = True
        elif chunk_size > 1 and c_idx == 1:
            # Mid-chunk video cut.
            reset[chunk_size // 2] = True

        seg_ids = torch.empty(chunk_size, dtype=torch.long)
        query_valid = torch.zeros(chunk_size, dtype=torch.bool)
        src_offset = torch.zeros(chunk_size, dtype=torch.long)
        tgt_offset = torch.zeros(chunk_size, dtype=torch.long)
        delta_t = torch.zeros(chunk_size, dtype=torch.long)
        target_action = a.clone()

        a_hist: list[Tensor] = []
        if chunks:
            prev_a = chunks[-1]["a"]
            for row in prev_a:
                a_hist.append(row)

        for k in range(chunk_size):
            if bool(reset[k]):
                seg_id += 1
                avail_in_seg = 0
            seg_ids[k] = seg_id
            a_hist.append(a[k])

            if avail_in_seg > 0:
                d_max = min(s_max, avail_in_seg)
                d = (
                    1
                    if d_max == 1
                    else int(torch.randint(1, d_max + 1, (1,), generator=gen).item())
                )
                is_past = bool(int(torch.randint(2, (1,), generator=gen).item()))
                # Ensure past queries also occur on L=1 so WorldModel gets gradient.
                if chunk_size == 1 and c_idx == num_chunks - 1:
                    is_past = True
                query_valid[k] = True
                if is_past:
                    src_offset[k] = 0
                    tgt_offset[k] = d
                    delta_t[k] = -d
                    target_action[k] = a_hist[-1 - d]
                else:
                    src_offset[k] = d
                    tgt_offset[k] = 0
                    delta_t[k] = d
                    target_action[k] = a[k]
            avail_in_seg += 1

        chunks.append(
            {
                "obs": obs,
                "u": u,
                "eps": eps,
                "pa_hidden": pa_hidden,
                "a": a,
                "reset": reset,
                "seg_id": seg_ids,
                "query_valid": query_valid,
                "src_offset": src_offset,
                "tgt_offset": tgt_offset,
                "delta_t": delta_t,
                "target_action": target_action,
                "mask": torch.ones(chunk_size, dtype=torch.bool),
            }
        )
    return chunks


def _assert_all_params_close(
    mods_a: list[torch.nn.Module | None],
    mods_b: list[torch.nn.Module | None],
    *,
    rtol: float = 1e-10,
    atol: float = 1e-10,
) -> None:
    for ma, mb in zip(mods_a, mods_b, strict=True):
        if ma is None or mb is None:
            assert ma is None and mb is None
            continue
        for pa, pb in zip(ma.parameters(), mb.parameters(), strict=True):
            assert torch.isfinite(pa).all()
            assert torch.isfinite(pb).all()
            torch.testing.assert_close(pa, pb, rtol=rtol, atol=atol)


class TestExactBPEquivalence:
    @pytest.mark.parametrize("kind", ["rmsprop", "adamw"])
    @pytest.mark.parametrize("backbone", ["mingru", "spatial_slot", "window_vit"])
    @pytest.mark.parametrize("chunk_size", [4, 1])
    @pytest.mark.parametrize("no_pa", [False, True], ids=["pa", "no_pa"])
    def test_multi_chunk_matches_bp_to_machine_precision(
        self, kind: str, backbone: str, chunk_size: int, no_pa: bool
    ):
        dt_step = 0.1
        s_max = 8
        tau = default_tau()
        learn_interval = STEPS_PER_BATCH * tau.period

        vae_bp, enc_bp, pred_bp, wm_bp, act_bp = _build_small_models(
            backbone=backbone, no_pa=no_pa, seed=10, dtype=torch.float64, window=6
        )
        vae_pc = copy.deepcopy(vae_bp)
        enc_pc = copy.deepcopy(enc_bp)
        pred_pc = copy.deepcopy(pred_bp)
        wm_pc = copy.deepcopy(wm_bp)
        act_pc = copy.deepcopy(act_bp)

        opts_bp_cfg = make_optimizers(
            vae=vae_bp,
            pa_encoder=enc_bp,
            pa_predictor=pred_bp,
            world_model=wm_bp,
            action_predictor=act_bp,
            kind=kind,
            tau=100.0,
            vae_tau=50.0,
            pa_tau=75.0,
            wm_tau=100.0,
            tau_m=8.0,
            tau_v=30.0,
            time_scale=float(chunk_size),
        )
        bound_bp = {
            "vae": opts_bp_cfg["vae"].bind(
                [p for p in vae_bp.parameters() if p.requires_grad]
            ),
            "wm": opts_bp_cfg["wm"].bind(
                [p for p in wm_bp.parameters() if p.requires_grad]
            ),
            "act_pred": opts_bp_cfg["act_pred"].bind(
                [p for p in act_bp.parameters() if p.requires_grad]
            ),
        }
        if enc_bp is not None and pred_bp is not None:
            bound_bp["pa_enc"] = opts_bp_cfg["pa_enc"].bind(
                [p for p in enc_bp.parameters() if p.requires_grad]
            )
            bound_bp["pa_pred"] = opts_bp_cfg["pa_pred"].bind(
                [p for p in pred_bp.parameters() if p.requires_grad]
            )
        bp_state = BPState.init(wm_bp, s_max=s_max, dtype=torch.float64)

        opts_pc = make_optimizers(
            vae=vae_pc,
            pa_encoder=enc_pc,
            pa_predictor=pred_pc,
            world_model=wm_pc,
            action_predictor=act_pc,
            kind=kind,
            tau=100.0,
            vae_tau=50.0,
            pa_tau=75.0,
            wm_tau=100.0,
            tau_m=8.0,
            tau_v=30.0,
            time_scale=float(chunk_size) * (dt_step / learn_interval),
        )
        net = SaccadePC(
            vae_pc,
            enc_pc,
            pred_pc,
            wm_pc,
            act_pc,
            chunk_size=chunk_size,
            tau=tau,
            optimizers=opts_pc,
            learn_interval=learn_interval,
            s_max=s_max,
            beta=1.5,
            device="cpu",
        )

        num_chunks = 5 if chunk_size == 1 else 3
        chunks = _make_synthetic_chunks(
            chunk_size,
            num_chunks,
            seed=77 + chunk_size,
            dtype=torch.float64,
            s_max=s_max,
        )
        if chunk_size == 1:
            assert int(chunks[0]["query_valid"].sum()) == 0
            assert int(chunks[2]["query_valid"].sum()) == 0

        with mujou.run_manually(net) as run:
            net.warmup(run)
            for chunk in chunks:
                bp_out = bp_chunk_step(
                    vae=vae_bp,
                    pa_encoder=enc_bp,
                    pa_predictor=pred_bp,
                    world_model=wm_bp,
                    action_predictor=act_bp,
                    state=bp_state,
                    optimizers=bound_bp,
                    sample=chunk,
                    dt_step=dt_step,
                    beta=1.5,
                )

                run.write({net.prev: chunk})
                for _ in range(STEPS_PER_BATCH):
                    run.step(tau.period)

                ws = run.read(net.wm_stats)
                assert int(ws["n_valid"]) == int(bp_out["n_valid"])
                torch.testing.assert_close(
                    ws["loss"].double(), bp_out["wm_loss"], rtol=1e-6, atol=1e-6
                )

                _assert_all_params_close(
                    [vae_pc, enc_pc, pred_pc, wm_pc, act_pc],
                    [vae_bp, enc_bp, pred_bp, wm_bp, act_bp],
                    rtol=1e-10,
                    atol=1e-10,
                )

        # Verify persistent ring and recurrent state match as well.
        for s_pc, s_bp in zip(
            net.wm.b_state.tensors, bp_state.b_state.tensors, strict=True
        ):
            torch.testing.assert_close(s_pc, s_bp, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(
            net.wm.ring.b, bp_state.ring.b, rtol=1e-10, atol=1e-10
        )

    def test_mingru_trace_l1_matches_bp_float64(self):
        dt_step = 0.1
        s_max = 6
        tau = default_tau()
        learn_interval = STEPS_PER_BATCH * tau.period

        vae_bp, enc_bp, pred_bp, wm_bp, act_bp = _build_small_models(
            backbone="mingru", no_pa=False, seed=21, dtype=torch.float64
        )
        vae_pc = copy.deepcopy(vae_bp)
        enc_pc = copy.deepcopy(enc_bp)
        pred_pc = copy.deepcopy(pred_bp)
        wm_pc = copy.deepcopy(wm_bp)
        act_pc = copy.deepcopy(act_bp)

        opts_bp_cfg = make_optimizers(
            vae=vae_bp,
            pa_encoder=enc_bp,
            pa_predictor=pred_bp,
            world_model=wm_bp,
            action_predictor=act_bp,
            kind="rmsprop",
            tau=15.0,
            time_scale=1.0,
        )
        assert enc_bp is not None and pred_bp is not None
        bound_bp = {
            k: opts_bp_cfg[k].bind([p for p in m.parameters() if p.requires_grad])
            for k, m in (
                ("vae", vae_bp),
                ("pa_enc", enc_bp),
                ("pa_pred", pred_bp),
                ("wm", wm_bp),
                ("act_pred", act_bp),
            )
        }
        bp_state = BPState.init(wm_bp, s_max=s_max, use_trace=True, dtype=torch.float64)

        opts_pc = make_optimizers(
            vae=vae_pc,
            pa_encoder=enc_pc,
            pa_predictor=pred_pc,
            world_model=wm_pc,
            action_predictor=act_pc,
            kind="rmsprop",
            tau=15.0,
            time_scale=dt_step / learn_interval,
        )
        net = SaccadePC(
            vae_pc,
            enc_pc,
            pred_pc,
            wm_pc,
            act_pc,
            chunk_size=1,
            tau=tau,
            optimizers=opts_pc,
            learn_interval=learn_interval,
            s_max=s_max,
            use_trace=True,
            device="cpu",
        )

        chunks = _make_synthetic_chunks(1, 5, seed=91, dtype=torch.float64, s_max=s_max)
        with mujou.run_manually(net) as run:
            net.warmup(run)
            for chunk in chunks:
                bp_chunk_step(
                    vae=vae_bp,
                    pa_encoder=enc_bp,
                    pa_predictor=pred_bp,
                    world_model=wm_bp,
                    action_predictor=act_bp,
                    state=bp_state,
                    optimizers=bound_bp,
                    sample=chunk,
                    dt_step=dt_step,
                )
                run.write({net.prev: chunk})
                for _ in range(STEPS_PER_BATCH):
                    run.step(tau.period)

                _assert_all_params_close(
                    [vae_pc, enc_pc, pred_pc, wm_pc, act_pc],
                    [vae_bp, enc_bp, pred_bp, wm_bp, act_bp],
                    rtol=1e-10,
                    atol=1e-10,
                )


class TestStageIsolationAndLocality:
    def test_unidirectional_stage_isolation(self):
        tau = default_tau()
        learn_interval = STEPS_PER_BATCH * tau.period
        chunks = _make_synthetic_chunks(3, 2, seed=55, dtype=torch.float64, s_max=6)

        # Base run A
        vae_a, enc_a, pred_a, wm_a, act_a = _build_small_models(
            seed=0, dtype=torch.float64
        )
        # Run B: identical Stage 1 & 2, completely different Stage 3 weights
        vae_b = copy.deepcopy(vae_a)
        enc_b = copy.deepcopy(enc_a)
        pred_b = copy.deepcopy(pred_a)
        _, _, _, wm_b, act_b = _build_small_models(seed=999, dtype=torch.float64)

        # Run C: identical Stage 1, completely different Stage 2 & 3 weights
        vae_c = copy.deepcopy(vae_a)
        _, enc_c, pred_c, wm_c, act_c = _build_small_models(
            seed=555, dtype=torch.float64
        )

        for vae_m, enc_m, pred_m, wm_m, act_m in (
            (vae_a, enc_a, pred_a, wm_a, act_a),
            (vae_b, enc_b, pred_b, wm_b, act_b),
            (vae_c, enc_c, pred_c, wm_c, act_c),
        ):
            opts = make_optimizers(
                vae=vae_m,
                pa_encoder=enc_m,
                pa_predictor=pred_m,
                world_model=wm_m,
                action_predictor=act_m,
                tau=20.0,
                time_scale=3.0 * (0.1 / learn_interval),
            )
            net = SaccadePC(
                vae_m,
                enc_m,
                pred_m,
                wm_m,
                act_m,
                chunk_size=3,
                tau=tau,
                optimizers=opts,
                learn_interval=learn_interval,
                s_max=6,
            )
            assert net.vae.next.recv_spec is None
            assert net.pa_enc is not None
            assert net.pa_enc.prev.send_spec is None
            assert net.pa_enc.full_out.recv_spec is None
            assert net.wm.prev.send_spec is None

            with mujou.run_manually(net) as run:
                run.step(tau.period)
                for chunk in chunks:
                    run.write({net.prev: chunk})
                    for _ in range(STEPS_PER_BATCH):
                        run.step(tau.period)

        # Stage 3 changes leave Stage 1 & Stage 2 bit-identical.
        assert enc_a is not None and enc_b is not None
        assert pred_a is not None and pred_b is not None
        for pa, pb in zip(vae_a.parameters(), vae_b.parameters(), strict=True):
            assert torch.equal(pa, pb)
        for pa, pb in zip(enc_a.parameters(), enc_b.parameters(), strict=True):
            assert torch.equal(pa, pb)
        for pa, pb in zip(pred_a.parameters(), pred_b.parameters(), strict=True):
            assert torch.equal(pa, pb)

        # Stage 2 changes leave Stage 1 bit-identical.
        for pa, pc_p in zip(vae_a.parameters(), vae_c.parameters(), strict=True):
            assert torch.equal(pa, pc_p)


class TestAsyncConvergenceAndPCDegeneration:
    @pytest.mark.parametrize("backbone", ["mingru", "spatial_slot", "window_vit"])
    def test_async_non_deadbeat_shuffled_schedule_converges(self, backbone: str):
        tau = default_tau()
        chunk_size = 3
        vae_m, enc_m, pred_m, wm_m, act_m = _build_small_models(
            backbone=backbone, seed=11, dtype=torch.float64
        )
        opts = make_optimizers(
            vae=vae_m,
            pa_encoder=enc_m,
            pa_predictor=pred_m,
            world_model=wm_m,
            action_predictor=act_m,
        )
        net = SaccadePC(
            vae_m,
            enc_m,
            pred_m,
            wm_m,
            act_m,
            chunk_size=chunk_size,
            tau=tau,
            optimizers=opts,
            learn_interval=math.inf,
            s_max=6,
        )
        chunk = _make_synthetic_chunks(chunk_size, 1, seed=12, dtype=torch.float64)[0]

        # Exact Stage 2 & Stage 3 credit oracles.
        assert enc_m is not None and pred_m is not None
        with torch.no_grad():
            y_tok = merge(vae_m.posterior(chunk["obs"])[0])
            e_full = enc_m(y_tok, None)

        h_ctx = torch.where(
            chunk["pa_hidden"][..., None],
            0.0,
            enc_m(y_tok, chunk["pa_hidden"]).detach(),
        ).requires_grad_()
        y_hat = pred_m(h_ctx, chunk["pa_hidden"])
        err = (y_hat - y_tok).square().mean(-1)
        pa_energy = (
            (err * chunk["pa_hidden"]).sum(1) / chunk["pa_hidden"].sum(1).clamp(min=1)
        ).sum()
        (want_g_pa,) = torch.autograd.grad(pa_energy, [h_ctx])

        if isinstance(wm_m, (StatefulMinGRUStack, SpatialSlotMinGRU)):
            with torch.no_grad():
                b_val, _ = wm_m(
                    e_full[None], chunk["a"][None], resets=chunk["reset"][None]
                )
        else:
            with torch.no_grad():
                b_val = wm_m.forward_windows(
                    e_full[None],
                    chunk["a"][None],
                    prefix_len=0,
                    segment_ids=chunk["seg_id"][None],
                )
        b_leaf = b_val.detach().requires_grad_()
        valid = chunk["query_valid"]
        src_idx = torch.arange(chunk_size) - chunk["src_offset"]
        tgt_idx = torch.arange(chunk_size) - chunk["tgt_offset"]
        b_q = b_leaf[0, src_idx.clamp(min=0)]
        e_tgt = e_full[tgt_idx.clamp(min=0)]
        pred_wm = act_m(b_q, chunk["target_action"], chunk["delta_t"])
        loss_wm = wm_loss(pred_wm, e_tgt, valid)
        (want_g_wm,) = torch.autograd.grad(loss_wm, [b_leaf])

        rng = random.Random(1234)
        assert net.pa_enc is not None and net.pa_pred is not None
        nodes = [net.inp, net.vae, net.pa_enc, net.pa_pred, net.wm, net.act_pred]
        dt_small = 0.5e-3
        with mujou.run_manually(net) as run:
            run.step(dt_small)
            run.write({net.prev: chunk})
            for _ in range(200):
                order = list(nodes)
                rng.shuffle(order)
                for node in order:
                    run.step(dt_small / len(nodes), node)
            got_r_pa = net.pa_enc.r.clone()
            got_lam_pa = net.pa_enc.lam.clone()
            got_r_wm = net.wm.r.clone()
            got_lam_wm = net.wm.lam.clone()

        torch.testing.assert_close(
            got_r_pa, torch.zeros_like(got_r_pa), rtol=0, atol=1e-9
        )
        torch.testing.assert_close(got_lam_pa, -want_g_pa, rtol=1e-8, atol=1e-9)
        torch.testing.assert_close(
            got_r_wm, torch.zeros_like(got_r_wm), rtol=0, atol=1e-9
        )
        torch.testing.assert_close(got_lam_wm, -want_g_wm, rtol=1e-8, atol=1e-9)

    def test_alpha_zero_degenerates_to_pc(self):
        tau_pc = pc.TimeConstants(h=4e-3, lam=math.inf, r=math.inf)
        chunk_size = 3
        vae_m, enc_m, pred_m, wm_m, act_m = _build_small_models(
            backbone="mingru", seed=17, dtype=torch.float64
        )
        opts = make_optimizers(
            vae=vae_m,
            pa_encoder=enc_m,
            pa_predictor=pred_m,
            world_model=wm_m,
            action_predictor=act_m,
        )
        net = SaccadePC(
            vae_m,
            enc_m,
            pred_m,
            wm_m,
            act_m,
            chunk_size=chunk_size,
            tau=tau_pc,
            optimizers=opts,
            learn_interval=math.inf,
            s_max=6,
        )
        chunk = _make_synthetic_chunks(chunk_size, 1, seed=19, dtype=torch.float64)[0]

        assert enc_m is not None and pred_m is not None
        with torch.no_grad():
            y_tok = merge(vae_m.posterior(chunk["obs"])[0])
            e_full = enc_m(y_tok, None)

        h_ctx = torch.where(
            chunk["pa_hidden"][..., None],
            0.0,
            enc_m(y_tok, chunk["pa_hidden"]).detach(),
        ).requires_grad_()
        y_hat = pred_m(h_ctx, chunk["pa_hidden"])
        err = (y_hat - y_tok).square().mean(-1)
        pa_energy = (
            (err * chunk["pa_hidden"]).sum(1) / chunk["pa_hidden"].sum(1).clamp(min=1)
        ).sum()
        (want_g_pa,) = torch.autograd.grad(pa_energy, [h_ctx])

        assert isinstance(wm_m, StatefulMinGRUStack)
        with torch.no_grad():
            b_val, _ = wm_m(e_full[None], chunk["a"][None], resets=chunk["reset"][None])
        b_leaf = b_val.detach().requires_grad_()
        src_idx = torch.arange(chunk_size) - chunk["src_offset"]
        tgt_idx = torch.arange(chunk_size) - chunk["tgt_offset"]
        pred_wm = act_m(
            b_leaf[0, src_idx.clamp(min=0)], chunk["target_action"], chunk["delta_t"]
        )
        loss_wm = wm_loss(pred_wm, e_full[tgt_idx.clamp(min=0)], chunk["query_valid"])
        (want_g_wm,) = torch.autograd.grad(loss_wm, [b_leaf])

        assert net.pa_enc is not None
        with mujou.run_manually(net) as run:
            run.step(1e-3)
            run.write({net.prev: chunk})
            for _ in range(160):
                run.step(1e-3)
            got_r_pa = net.pa_enc.r.clone()
            got_lam_pa = net.pa_enc.lam.clone()
            got_r_wm = net.wm.r.clone()
            got_lam_wm = net.wm.lam.clone()

        assert torch.equal(got_lam_pa, torch.zeros_like(got_lam_pa))
        torch.testing.assert_close(got_r_pa, -want_g_pa, rtol=1e-10, atol=1e-10)
        assert torch.equal(got_lam_wm, torch.zeros_like(got_lam_wm))
        torch.testing.assert_close(got_r_wm, -want_g_wm, rtol=1e-10, atol=1e-10)


class TestStateDictResumeAndPrecision:
    @pytest.mark.parametrize(
        ("backbone", "chunk_size", "use_trace"),
        [
            ("mingru", 4, False),
            ("spatial_slot", 4, False),
            ("window_vit", 4, False),
            ("mingru", 1, True),
        ],
    )
    def test_bit_exact_state_dict_resume_across_chunk_boundaries(
        self, backbone: str, chunk_size: int, use_trace: bool
    ):
        tau = default_tau()
        learn_interval = STEPS_PER_BATCH * tau.period
        s_max = 8
        chunks = _make_synthetic_chunks(
            chunk_size, 4, seed=40 + chunk_size, dtype=torch.float32, s_max=s_max
        )

        vae_a, enc_a, pred_a, wm_a, act_a = _build_small_models(
            backbone=backbone, seed=5, dtype=torch.float32, window=6
        )
        opts_a = make_optimizers(
            vae=vae_a,
            pa_encoder=enc_a,
            pa_predictor=pred_a,
            world_model=wm_a,
            action_predictor=act_a,
            tau=100.0,
            time_scale=float(chunk_size) * (0.1 / learn_interval),
        )
        net_a = SaccadePC(
            vae_a,
            enc_a,
            pred_a,
            wm_a,
            act_a,
            chunk_size=chunk_size,
            tau=tau,
            optimizers=opts_a,
            learn_interval=learn_interval,
            s_max=s_max,
            use_trace=use_trace,
        )

        # Build independent network B with completely different initial weights.
        vae_b, enc_b, pred_b, wm_b, act_b = _build_small_models(
            backbone=backbone, seed=888, dtype=torch.float32, window=6
        )
        opts_b = make_optimizers(
            vae=vae_b,
            pa_encoder=enc_b,
            pa_predictor=pred_b,
            world_model=wm_b,
            action_predictor=act_b,
            tau=100.0,
            time_scale=float(chunk_size) * (0.1 / learn_interval),
        )
        net_b = SaccadePC(
            vae_b,
            enc_b,
            pred_b,
            wm_b,
            act_b,
            chunk_size=chunk_size,
            tau=tau,
            optimizers=opts_b,
            learn_interval=learn_interval,
            s_max=s_max,
            use_trace=use_trace,
        )

        with mujou.run_manually(net_a) as run_a:
            run_a.step(tau.period)
            for chunk in chunks[:2]:
                run_a.write({net_a.prev: chunk})
                for _ in range(STEPS_PER_BATCH):
                    run_a.step(tau.period)
            saved = run_a.state_dict()
            for chunk in chunks[2:]:
                run_a.write({net_a.prev: chunk})
                for _ in range(STEPS_PER_BATCH):
                    run_a.step(tau.period)

        with mujou.run_manually(net_b, state=saved) as run_b:
            for chunk in chunks[2:]:
                run_b.write({net_b.prev: chunk})
                for _ in range(STEPS_PER_BATCH):
                    run_b.step(tau.period)

        for ma, mb in (
            (vae_a, vae_b),
            (enc_a, enc_b),
            (pred_a, pred_b),
            (wm_a, wm_b),
            (act_a, act_b),
        ):
            assert ma is not None and mb is not None
            for pa, pb in zip(ma.parameters(), mb.parameters(), strict=True):
                assert torch.equal(pa, pb)
        assert torch.equal(net_a.wm.ring.b, net_b.wm.ring.b)
        assert torch.equal(net_a.wm.ring.e, net_b.wm.ring.e)
        for sa, sb in zip(
            net_a.wm.b_state.tensors, net_b.wm.b_state.tensors, strict=True
        ):
            assert torch.equal(sa, sb)

    def test_bf16_keeps_pc_states_fp32(self):
        tau = default_tau()
        learn_interval = STEPS_PER_BATCH * tau.period
        chunk_size = 2
        chunks = _make_synthetic_chunks(
            chunk_size, 2, seed=63, dtype=torch.float32, s_max=4
        )

        vae_e, enc_e, pred_e, wm_e, act_e = _build_small_models(
            backbone="mingru", seed=7, dtype=torch.float32
        )
        vae_bf = copy.deepcopy(vae_e)
        enc_bf = copy.deepcopy(enc_e)
        pred_bf = copy.deepcopy(pred_e)
        wm_bf = copy.deepcopy(wm_e)
        act_bf = copy.deepcopy(act_e)

        opts_e = make_optimizers(
            vae=vae_e,
            pa_encoder=enc_e,
            pa_predictor=pred_e,
            world_model=wm_e,
            action_predictor=act_e,
            time_scale=float(chunk_size) * (0.1 / learn_interval),
        )
        opts_bf = make_optimizers(
            vae=vae_bf,
            pa_encoder=enc_bf,
            pa_predictor=pred_bf,
            world_model=wm_bf,
            action_predictor=act_bf,
            time_scale=float(chunk_size) * (0.1 / learn_interval),
        )

        net_e = SaccadePC(
            vae_e,
            enc_e,
            pred_e,
            wm_e,
            act_e,
            chunk_size=chunk_size,
            tau=tau,
            optimizers=opts_e,
            learn_interval=learn_interval,
            precision="fp32",
            compile_model=False,
        )
        net_bf = SaccadePC(
            vae_bf,
            enc_bf,
            pred_bf,
            wm_bf,
            act_bf,
            chunk_size=chunk_size,
            tau=tau,
            optimizers=opts_bf,
            learn_interval=learn_interval,
            precision="bf16",
            compile_model=False,
        )

        with mujou.run_manually(net_e) as r_e, mujou.run_manually(net_bf) as r_bf:
            r_e.step(tau.period)
            r_bf.step(tau.period)
            for chunk in chunks:
                r_e.write({net_e.prev: chunk})
                r_bf.write({net_bf.prev: chunk})
                for _ in range(STEPS_PER_BATCH):
                    r_e.step(tau.period)
                    r_bf.step(tau.period)

        assert net_bf.pa_enc is not None
        assert net_bf.pa_enc.r.dtype == torch.float32
        assert net_bf.pa_enc.lam.dtype == torch.float32
        assert net_bf.wm.r.dtype == torch.float32
        assert net_bf.wm.lam.dtype == torch.float32
        assert vae_bf.log_sigma.dtype == torch.float32
        assert net_bf.wm.ring.b.dtype == torch.float32

    def test_spatial_slot_rejects_use_trace_and_runs_bf16_pc_alm(self):
        vae, enc, pred, wm, act = _build_small_models(
            backbone="spatial_slot", seed=13, dtype=torch.float32
        )
        with pytest.raises(ValueError, match="use_trace"):
            BPState.init(wm, s_max=4, use_trace=True)

        tau = default_tau()
        learn_interval = STEPS_PER_BATCH * tau.period
        opts = make_optimizers(
            vae=vae,
            pa_encoder=enc,
            pa_predictor=pred,
            world_model=wm,
            action_predictor=act,
            time_scale=2.0 * (0.1 / learn_interval),
        )
        with pytest.raises(ValueError, match="use_trace"):
            SaccadePC(
                vae,
                enc,
                pred,
                wm,
                act,
                chunk_size=1,
                tau=tau,
                optimizers=opts,
                learn_interval=learn_interval,
                use_trace=True,
            )

        net_bf = SaccadePC(
            vae,
            enc,
            pred,
            wm,
            act,
            chunk_size=2,
            tau=tau,
            optimizers=opts,
            learn_interval=learn_interval,
            precision="bf16",
            compile_model=False,
        )
        chunks = _make_synthetic_chunks(2, 2, seed=64, dtype=torch.float32, s_max=4)
        with mujou.run_manually(net_bf) as r_bf:
            r_bf.step(tau.period)
            for chunk in chunks:
                r_bf.write({net_bf.prev: chunk})
                for _ in range(STEPS_PER_BATCH):
                    r_bf.step(tau.period)
        assert net_bf.wm.r.dtype == torch.float32
        assert net_bf.wm.ring.b.dtype == torch.float32
        for s in net_bf.wm.b_state.tensors:
            assert s.dtype == torch.float32 and torch.isfinite(s).all()


def _make_batched_chunks(
    batch_size: int,
    chunk_size: int,
    num_chunks: int,
    *,
    seed: int = 123,
    dtype: torch.dtype = torch.float64,
    s_max: int = 8,
    partial_mask: bool = False,
) -> list[dict[str, Tensor]]:
    per_stream = [
        _make_synthetic_chunks(
            chunk_size,
            num_chunks,
            seed=seed + 100 * b,
            dtype=dtype,
            s_max=s_max,
        )
        for b in range(batch_size)
    ]
    batched: list[dict[str, Tensor]] = []
    for c_idx in range(num_chunks):
        keys = per_stream[0][c_idx].keys()
        chunk = {
            k: torch.stack([per_stream[b][c_idx][k] for b in range(batch_size)], dim=0)
            for k in keys
        }
        if partial_mask and c_idx == 0 and batch_size > 1:
            chunk["mask"][0, -1] = False
        batched.append(chunk)
    return batched


class _RecordingBoundOpt(BoundOptimizer):
    """Thin wrapper recording exact pre-step parameter gradients while delegating to ``inner``."""

    def __init__(self, inner: BoundOptimizer) -> None:
        self._inner = inner
        self.last_grads: list[Tensor] = []

    @override
    def step_(self, grads: Sequence[Tensor], elapsed: float) -> None:
        self.last_grads = [g.detach().clone() for g in grads]
        self._inner.step_(list(grads), elapsed)

    @override
    def state_dict(self) -> Any:
        return self._inner.state_dict()

    @override
    def load_state_dict(self, state: Any, /) -> None:
        self._inner.load_state_dict(state)


def _bind_recording(
    opts: Mapping[str, Any], mods: Mapping[str, torch.nn.Module]
) -> dict[str, _RecordingBoundOpt]:
    return {
        k: _RecordingBoundOpt(
            opts[k].bind([p for p in m.parameters() if p.requires_grad])
        )
        for k, m in mods.items()
    }


def _assert_all_grads_close(
    opts_a: Mapping[str, _RecordingBoundOpt],
    opts_b: Mapping[str, _RecordingBoundOpt],
    *,
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> None:
    for k in opts_a:
        for ga, gb in zip(opts_a[k].last_grads, opts_b[k].last_grads, strict=True):
            torch.testing.assert_close(ga, gb, rtol=rtol, atol=atol)


class TestBatchedBPChunkStep:
    @pytest.mark.parametrize(
        ("backbone", "entry_mlp", "pre_norm", "act_depth"),
        [
            ("mingru", False, False, 1),
            ("mingru", True, True, 2),
            ("spatial_slot", False, False, 1),
            ("window_vit", False, False, 1),
        ],
    )
    def test_b1_5d_matches_4d_to_float64_machine_precision(
        self,
        backbone: str,
        entry_mlp: bool,
        pre_norm: bool,
        act_depth: int,
    ):
        enc_width = 64
        d_belief = 32
        with torch.random.fork_rng(devices=[]):
            vae_4d = build_vae(seed=30, width=8).to(torch.float64)
            pa_enc_4d, pa_pred_4d = build_pa(
                seed=31,
                width=enc_width,
                heads=2,
                depth=2,
                pred_width=32,
                pred_heads=2,
                pred_depth=1,
            )
            pa_enc_4d = pa_enc_4d.to(torch.float64)
            pa_pred_4d = pa_pred_4d.to(torch.float64)
            torch.manual_seed(32)
            wm_4d: WorldModel
            slot_dim: int | None = None
            mem_grid = 4
            if backbone == "mingru":
                wm_4d = StatefulMinGRUStack(
                    d_in_pa=enc_width,
                    grid=PA_GRID,
                    entry_channels=8,
                    d_model=d_belief,
                    layers=2,
                    entry_mlp=entry_mlp,
                    entry_hidden=16,
                    pre_norm=pre_norm,
                ).to(torch.float64)
            elif backbone == "spatial_slot":
                mem_grid = 2
                slot_dim = 8
                wm_4d = SpatialSlotMinGRU(
                    d_in_pa=enc_width,
                    grid=PA_GRID,
                    entry_channels=8,
                    mem_grid=mem_grid,
                    d_slot=slot_dim,
                    slot_sigma=0.4,
                    entry_hidden=16,
                    layers=2,
                ).to(torch.float64)
            else:
                wm_4d = CausalWindowViT(
                    d_in_pa=enc_width,
                    grid=PA_GRID,
                    entry_channels=8,
                    width=48,
                    heads=2,
                    depth=2,
                    d_out=d_belief,
                    window=6,
                ).to(torch.float64)
            torch.manual_seed(33)
            act_4d = ActionPredictor(
                d_belief=d_belief,
                width=32,
                heads=2,
                depth=act_depth,
                target_dim=enc_width,
                grid=PA_GRID,
                mem_grid=mem_grid,
                slot_dim=slot_dim,
            ).to(torch.float64)

        vae_5d = copy.deepcopy(vae_4d)
        pa_enc_5d = copy.deepcopy(pa_enc_4d)
        pa_pred_5d = copy.deepcopy(pa_pred_4d)
        wm_5d = copy.deepcopy(wm_4d)
        act_5d = copy.deepcopy(act_4d)

        def _bind_all(vae_m, enc_m, pred_m, wm_m, act_m):
            opts = make_optimizers(
                vae=vae_m,
                pa_encoder=enc_m,
                pa_predictor=pred_m,
                world_model=wm_m,
                action_predictor=act_m,
                kind="rmsprop",
                tau=50.0,
                time_scale=4.0,
            )
            return _bind_recording(
                opts,
                {
                    "vae": vae_m,
                    "pa_enc": enc_m,
                    "pa_pred": pred_m,
                    "wm": wm_m,
                    "act_pred": act_m,
                },
            )

        bound_4d = _bind_all(vae_4d, pa_enc_4d, pa_pred_4d, wm_4d, act_4d)
        bound_5d = _bind_all(vae_5d, pa_enc_5d, pa_pred_5d, wm_5d, act_5d)
        state_4d = BPState.init(wm_4d, s_max=8, batch_size=1, dtype=torch.float64)
        state_5d = BPState.init(wm_5d, s_max=8, batch_size=1, dtype=torch.float64)

        chunks_4d = _make_synthetic_chunks(4, 3, seed=71, dtype=torch.float64, s_max=8)
        chunks_5d = [{k: v.unsqueeze(0) for k, v in c.items()} for c in chunks_4d]

        for c4, c5 in zip(chunks_4d, chunks_5d, strict=True):
            out_4d = bp_chunk_step(
                vae=vae_4d,
                pa_encoder=pa_enc_4d,
                pa_predictor=pa_pred_4d,
                world_model=wm_4d,
                action_predictor=act_4d,
                state=state_4d,
                optimizers=bound_4d,
                sample=c4,
                dt_step=0.1,
                beta=1.2,
            )
            out_5d = bp_chunk_step(
                vae=vae_5d,
                pa_encoder=pa_enc_5d,
                pa_predictor=pa_pred_5d,
                world_model=wm_5d,
                action_predictor=act_5d,
                state=state_5d,
                optimizers=bound_5d,
                sample=c5,
                dt_step=0.1,
                beta=1.2,
                glimpse_micro_batch=2,
            )

            for k in ("elbo", "nll", "kl", "sq", "pa_loss", "wm_loss"):
                torch.testing.assert_close(out_5d[k], out_4d[k], rtol=1e-12, atol=1e-12)
            assert int(out_5d["n_valid"]) == int(out_4d["n_valid"])
            torch.testing.assert_close(
                out_5d["b_seq"], out_4d["b_seq"], rtol=1e-12, atol=1e-12
            )
            torch.testing.assert_close(
                out_5d["e_seq"][0], out_4d["e_seq"], rtol=1e-12, atol=1e-12
            )
            _assert_all_grads_close(bound_5d, bound_4d, rtol=1e-12, atol=1e-12)
            _assert_all_params_close(
                [vae_5d, pa_enc_5d, pa_pred_5d, wm_5d, act_5d],
                [vae_4d, pa_enc_4d, pa_pred_4d, wm_4d, act_4d],
                rtol=1e-10,
                atol=1e-10,
            )

    def test_glimpse_micro_batch_matches_full_batch_to_float64_precision(self):
        vae_full, enc_full, pred_full, wm_full, act_full = _build_small_models(
            backbone="mingru", seed=41, dtype=torch.float64
        )
        vae_mb = copy.deepcopy(vae_full)
        enc_mb = copy.deepcopy(enc_full)
        pred_mb = copy.deepcopy(pred_full)
        wm_mb = copy.deepcopy(wm_full)
        act_mb = copy.deepcopy(act_full)
        assert enc_full is not None and pred_full is not None
        assert enc_mb is not None and pred_mb is not None

        def _bind(vae_m, enc_m, pred_m, wm_m, act_m):
            opts = make_optimizers(
                vae=vae_m,
                pa_encoder=enc_m,
                pa_predictor=pred_m,
                world_model=wm_m,
                action_predictor=act_m,
                kind="adamw",
                tau=40.0,
                time_scale=12.0,
            )
            return _bind_recording(
                opts,
                {
                    "vae": vae_m,
                    "pa_enc": enc_m,
                    "pa_pred": pred_m,
                    "wm": wm_m,
                    "act_pred": act_m,
                },
            )

        bound_full = _bind(vae_full, enc_full, pred_full, wm_full, act_full)
        bound_mb = _bind(vae_mb, enc_mb, pred_mb, wm_mb, act_mb)
        state_full = BPState.init(wm_full, s_max=8, batch_size=3, dtype=torch.float64)
        state_mb = BPState.init(wm_mb, s_max=8, batch_size=3, dtype=torch.float64)

        chunks = _make_batched_chunks(
            3, 4, 2, seed=99, dtype=torch.float64, s_max=8, partial_mask=True
        )
        for chunk in chunks:
            out_full = bp_chunk_step(
                vae=vae_full,
                pa_encoder=enc_full,
                pa_predictor=pred_full,
                world_model=wm_full,
                action_predictor=act_full,
                state=state_full,
                optimizers=bound_full,
                sample=chunk,
                dt_step=0.1,
                glimpse_micro_batch=12,
            )
            out_mb = bp_chunk_step(
                vae=vae_mb,
                pa_encoder=enc_mb,
                pa_predictor=pred_mb,
                world_model=wm_mb,
                action_predictor=act_mb,
                state=state_mb,
                optimizers=bound_mb,
                sample=chunk,
                dt_step=0.1,
                glimpse_micro_batch=2,
            )
            for k in ("elbo", "nll", "kl", "sq", "pa_loss", "wm_loss"):
                torch.testing.assert_close(
                    out_mb[k], out_full[k], rtol=1e-12, atol=1e-12
                )
            torch.testing.assert_close(
                out_mb["b_seq"], out_full["b_seq"], rtol=1e-12, atol=1e-12
            )
            _assert_all_grads_close(bound_mb, bound_full, rtol=1e-12, atol=1e-12)
            _assert_all_params_close(
                [vae_mb, enc_mb, pred_mb, wm_mb, act_mb],
                [vae_full, enc_full, pred_full, wm_full, act_full],
                rtol=1e-10,
                atol=1e-10,
            )

    def test_batched_window_vit_direct_forward_matches_windows_and_mingru_resume(
        self,
    ):
        # 1. CausalWindowViT(window=4) direct forward path (L == window, reset[:, 0].all())
        #    matches forward_windows to < 1e-12 in float64.
        vae_d, enc_d, pred_d, wm_d, act_d = _build_small_models(
            backbone="window_vit", seed=51, dtype=torch.float64, window=4
        )
        assert isinstance(wm_d, CausalWindowViT)
        assert enc_d is not None and pred_d is not None
        opts_d = make_optimizers(
            vae=vae_d,
            pa_encoder=enc_d,
            pa_predictor=pred_d,
            world_model=wm_d,
            action_predictor=act_d,
            time_scale=12.0,
        )
        bound_d = {
            k: opts_d[k].bind([p for p in m.parameters() if p.requires_grad])
            for k, m in (
                ("vae", vae_d),
                ("pa_enc", enc_d),
                ("pa_pred", pred_d),
                ("wm", wm_d),
                ("act_pred", act_d),
            )
        }
        state_d = BPState.init(wm_d, s_max=4, batch_size=3, dtype=torch.float64)
        chunk = _make_batched_chunks(3, 4, 1, seed=65, dtype=torch.float64, s_max=4)[0]
        assert bool(chunk["reset"][:, 0].all()) and not bool(
            chunk["reset"][:, 1:].any()
        )

        with torch.no_grad():
            e_ref = enc_d(
                merge(vae_d.posterior(chunk["obs"].reshape(12, 3, 128, 128))[0]), None
            ).reshape(3, 4, 64, -1)
            b_win = wm_d.forward_windows(
                e_ref, chunk["a"], prefix_len=0, segment_ids=chunk["seg_id"]
            )

        out_d = bp_chunk_step(
            vae=vae_d,
            pa_encoder=enc_d,
            pa_predictor=pred_d,
            world_model=wm_d,
            action_predictor=act_d,
            state=state_d,
            optimizers=bound_d,
            sample=chunk,
            dt_step=0.1,
            glimpse_micro_batch=5,
        )
        torch.testing.assert_close(out_d["b_seq"], b_win, rtol=1e-12, atol=1e-12)

        # 2. Batched (B_img=3, L=4) with StatefulMinGRUStack(entry_mlp=True, pre_norm=True)
        #    + ActionPredictor(depth=2) and BPState resume.
        vae_m = build_vae(seed=60, width=8).to(torch.float64)
        enc_m, pred_m = build_pa(
            seed=61, width=64, heads=2, depth=2, pred_width=32, pred_heads=2
        )
        enc_m, pred_m = enc_m.to(torch.float64), pred_m.to(torch.float64)
        wm_m = StatefulMinGRUStack(
            d_in_pa=64,
            grid=PA_GRID,
            entry_channels=8,
            d_model=32,
            layers=2,
            entry_mlp=True,
            entry_hidden=16,
            pre_norm=True,
        ).to(torch.float64)
        act_m = ActionPredictor(
            d_belief=32, width=32, heads=2, depth=2, target_dim=64, grid=PA_GRID
        ).to(torch.float64)
        opts_m = make_optimizers(
            vae=vae_m,
            pa_encoder=enc_m,
            pa_predictor=pred_m,
            world_model=wm_m,
            action_predictor=act_m,
            time_scale=12.0,
        )
        bound_m = {
            k: opts_m[k].bind([p for p in m.parameters() if p.requires_grad])
            for k, m in (
                ("vae", vae_m),
                ("pa_enc", enc_m),
                ("pa_pred", pred_m),
                ("wm", wm_m),
                ("act_pred", act_m),
            )
        }
        state_a = BPState.init(wm_m, s_max=8, batch_size=3, dtype=torch.float64)
        state_b = BPState.init(wm_m, s_max=8, batch_size=3, dtype=torch.float64)
        chunks_m = _make_batched_chunks(3, 4, 2, seed=72, dtype=torch.float64, s_max=8)

        bp_chunk_step(
            vae=vae_m,
            pa_encoder=enc_m,
            pa_predictor=pred_m,
            world_model=wm_m,
            action_predictor=act_m,
            state=state_a,
            optimizers=bound_m,
            sample=chunks_m[0],
            dt_step=0.1,
            glimpse_micro_batch=4,
        )
        state_b.load_state_dict(copy.deepcopy(state_a.state_dict()))
        assert torch.equal(state_a.ring.b, state_b.ring.b)
        for sa, sb in zip(
            state_a.b_state.tensors, state_b.b_state.tensors, strict=True
        ):
            assert torch.equal(sa, sb)

        vae_m2 = copy.deepcopy(vae_m)
        enc_m2 = copy.deepcopy(enc_m)
        pred_m2 = copy.deepcopy(pred_m)
        wm_m2 = copy.deepcopy(wm_m)
        act_m2 = copy.deepcopy(act_m)
        opts_m2 = make_optimizers(
            vae=vae_m2,
            pa_encoder=enc_m2,
            pa_predictor=pred_m2,
            world_model=wm_m2,
            action_predictor=act_m2,
            time_scale=12.0,
        )
        bound_m2 = {
            k: opts_m2[k].bind([p for p in m.parameters() if p.requires_grad])
            for k, m in (
                ("vae", vae_m2),
                ("pa_enc", enc_m2),
                ("pa_pred", pred_m2),
                ("wm", wm_m2),
                ("act_pred", act_m2),
            )
        }
        for k in bound_m2:
            bound_m2[k].load_state_dict(copy.deepcopy(bound_m[k].state_dict()))

        out_a = bp_chunk_step(
            vae=vae_m,
            pa_encoder=enc_m,
            pa_predictor=pred_m,
            world_model=wm_m,
            action_predictor=act_m,
            state=state_a,
            optimizers=bound_m,
            sample=chunks_m[1],
            dt_step=0.1,
            glimpse_micro_batch=4,
        )
        out_b = bp_chunk_step(
            vae=vae_m2,
            pa_encoder=enc_m2,
            pa_predictor=pred_m2,
            world_model=wm_m2,
            action_predictor=act_m2,
            state=state_b,
            optimizers=bound_m2,
            sample=chunks_m[1],
            dt_step=0.1,
            glimpse_micro_batch=4,
        )
        torch.testing.assert_close(out_a["b_seq"], out_b["b_seq"], rtol=0, atol=0)
        _assert_all_params_close(
            [vae_m, enc_m, pred_m, wm_m, act_m],
            [vae_m2, enc_m2, pred_m2, wm_m2, act_m2],
            rtol=0,
            atol=0,
        )


def _freeze_modules(*mods: torch.nn.Module | None) -> None:
    for mod in mods:
        if mod is not None:
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)


def _snapshot_params(*mods: torch.nn.Module | None) -> list[list[Tensor]]:
    return [
        [p.detach().clone() for p in mod.parameters()]
        for mod in mods
        if mod is not None
    ]


def _assert_params_unchanged(
    mods: Sequence[torch.nn.Module | None], snaps: Sequence[Sequence[Tensor]]
) -> None:
    active = [m for m in mods if m is not None]
    for mod, snap in zip(active, snaps, strict=True):
        for p, p0 in zip(mod.parameters(), snap, strict=True):
            assert torch.equal(p, p0)


class TestMaskAndFrozenVaePa:
    @pytest.mark.parametrize("mode", ["single", "multi_block"])
    def test_draw_spatial_rect_masks_gpu_bounds_and_determinism(
        self, mode: str
    ) -> None:
        grid = PA_GRID
        n_tok = grid * grid
        gen_a = torch.Generator(device="cpu").manual_seed(1234)
        gen_b = torch.Generator(device="cpu").manual_seed(1234)

        masks_a = draw_spatial_rect_masks_gpu(
            64, grid=grid, mode=mode, generator=gen_a, device="cpu"
        )
        masks_b = draw_spatial_rect_masks_gpu(
            64, grid=grid, mode=mode, generator=gen_b, device="cpu"
        )
        assert masks_a.shape == (64, n_tok)
        assert masks_a.dtype == torch.bool
        assert torch.equal(masks_a, masks_b)

        counts = masks_a.sum(dim=1)
        assert bool((counts >= 1).all())
        assert bool((counts < n_tok).all())
        if mode == "single":
            lo = math.ceil(0.25 * n_tok)
            hi = math.floor(0.75 * n_tok)
            assert bool((counts >= lo).all())
            assert bool((counts <= hi).all())
            # Verify each mask is a single contiguous rectangle.
            for m in masks_a.reshape(64, grid, grid):
                coords = m.nonzero(as_tuple=False)
                r_span = int(coords[:, 0].max() - coords[:, 0].min()) + 1
                c_span = int(coords[:, 1].max() - coords[:, 1].min()) + 1
                assert r_span * c_span == int(m.sum())

        empty = draw_spatial_rect_masks_gpu(0, grid=grid, mode=mode, device="cpu")
        assert empty.shape == (0, n_tok)
        assert empty.dtype == torch.bool

        with pytest.raises(ValueError, match="mode"):
            draw_spatial_rect_masks_gpu(4, grid=grid, mode="invalid")
        with pytest.raises(ValueError, match="b >= 0"):
            draw_spatial_rect_masks_gpu(-1, grid=grid, mode=mode)

        if torch.cuda.is_available():
            c_gen_a = torch.Generator(device="cuda").manual_seed(7)
            c_gen_b = torch.Generator(device="cuda").manual_seed(7)
            c_a = draw_spatial_rect_masks_gpu(
                16, grid=grid, mode=mode, generator=c_gen_a, device="cuda"
            )
            c_b = draw_spatial_rect_masks_gpu(
                16, grid=grid, mode=mode, generator=c_gen_b, device="cuda"
            )
            assert c_a.device.type == "cuda"
            assert torch.equal(c_a, c_b)
            assert bool((c_a.sum(dim=1) >= 1).all())
            assert bool((c_a.sum(dim=1) < n_tok).all())

    @pytest.mark.parametrize("batched", [False, True], ids=["4d", "5d"])
    def test_bp_chunk_step_freeze_vae_pa_skips_stage12_and_trains_stage3(
        self, monkeypatch: pytest.MonkeyPatch, batched: bool
    ) -> None:
        vae, pa_enc, pa_pred, wm, act = _build_small_models(
            backbone="mingru", no_pa=False, seed=31, dtype=torch.float64
        )
        assert pa_enc is not None and pa_pred is not None

        # Clone an unfrozen reference with identical initial weights for step-1 parity.
        vae_ref = copy.deepcopy(vae)
        enc_ref = copy.deepcopy(pa_enc)
        pred_ref = copy.deepcopy(pa_pred)
        wm_ref = copy.deepcopy(wm)
        act_ref = copy.deepcopy(act)

        _freeze_modules(vae, pa_enc, pa_pred)
        snaps = _snapshot_params(vae, pa_enc, pa_pred)
        wm_snap0 = _snapshot_params(wm, act)

        def _forbid_decode(*_args: Any, **_kwargs: Any) -> Tensor:
            raise AssertionError(
                "vae.decode must not be called when freeze_vae_pa=True"
            )

        def _forbid_pa_pred(*_args: Any, **_kwargs: Any) -> Tensor:
            raise AssertionError(
                "pa_predictor.forward must not be called when freeze_vae_pa=True"
            )

        monkeypatch.setattr(vae, "decode", _forbid_decode)
        monkeypatch.setattr(pa_pred, "forward", _forbid_pa_pred)

        batch_size = 2 if batched else 1
        chunk_size = 4
        time_scale = float(batch_size * chunk_size)

        opts_cfg = make_optimizers(
            vae=vae,
            pa_encoder=pa_enc,
            pa_predictor=pa_pred,
            world_model=wm,
            action_predictor=act,
            kind="adamw",
            tau=40.0,
            time_scale=time_scale,
        )
        bound = {
            name: opts_cfg[name].bind([p for p in mod.parameters() if p.requires_grad])
            for name, mod in (
                ("vae", vae),
                ("pa_enc", pa_enc),
                ("pa_pred", pa_pred),
                ("wm", wm),
                ("act_pred", act),
            )
        }
        # Empty-bound optimizers must round-trip state_dict cleanly.
        for frozen_key in ("vae", "pa_enc", "pa_pred"):
            sd = copy.deepcopy(bound[frozen_key].state_dict())
            bound[frozen_key].load_state_dict(sd)

        opts_ref_cfg = make_optimizers(
            vae=vae_ref,
            pa_encoder=enc_ref,
            pa_predictor=pred_ref,
            world_model=wm_ref,
            action_predictor=act_ref,
            kind="adamw",
            tau=40.0,
            time_scale=time_scale,
        )
        bound_ref = {
            name: opts_ref_cfg[name].bind(
                [p for p in mod.parameters() if p.requires_grad]
            )
            for name, mod in (
                ("vae", vae_ref),
                ("pa_enc", enc_ref),
                ("pa_pred", pred_ref),
                ("wm", wm_ref),
                ("act_pred", act_ref),
            )
        }

        state = BPState.init(wm, s_max=8, batch_size=batch_size, dtype=torch.float64)
        state_ref = BPState.init(
            wm_ref, s_max=8, batch_size=batch_size, dtype=torch.float64
        )
        chunks = (
            _make_batched_chunks(
                batch_size, chunk_size, 3, seed=101, dtype=torch.float64, s_max=8
            )
            if batched
            else _make_synthetic_chunks(
                chunk_size, 3, seed=101, dtype=torch.float64, s_max=8
            )
        )

        # Step 1: frozen Stage 3 must match unfrozen Stage 3 identically (pre-update e_seq).
        out1 = bp_chunk_step(
            vae=vae,
            pa_encoder=pa_enc,
            pa_predictor=pa_pred,
            world_model=wm,
            action_predictor=act,
            state=state,
            optimizers=bound,
            sample=chunks[0],
            dt_step=0.1,
            glimpse_micro_batch=3,
        )
        out1_ref = bp_chunk_step(
            vae=vae_ref,
            pa_encoder=enc_ref,
            pa_predictor=pred_ref,
            world_model=wm_ref,
            action_predictor=act_ref,
            state=state_ref,
            optimizers=bound_ref,
            sample=chunks[0],
            dt_step=0.1,
            glimpse_micro_batch=3,
        )
        for zero_key in ("elbo", "nll", "kl", "sq", "pa_loss"):
            assert float(out1[zero_key]) == 0.0
        torch.testing.assert_close(
            out1["e_seq"], out1_ref["e_seq"], rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            out1["b_seq"], out1_ref["b_seq"], rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            out1["wm_loss"], out1_ref["wm_loss"], rtol=1e-12, atol=1e-12
        )
        _assert_params_unchanged([vae, pa_enc, pa_pred], snaps)
        _assert_all_params_close([wm, act], [wm_ref, act_ref], rtol=1e-12, atol=1e-12)

        # Multi-step: verify frozen weights stay unchanged and Stage 3 matches a
        # fresh downstream step given the exact same detached e_seq.
        for chunk in chunks[1:]:
            # Snapshot pre-step Stage 3 to verify downstream step equivalence.
            wm_mirror = copy.deepcopy(wm)
            act_mirror = copy.deepcopy(act)
            state_mirror = BPState.init(
                wm_mirror, s_max=8, batch_size=batch_size, dtype=torch.float64
            )
            state_mirror.load_state_dict(copy.deepcopy(state.state_dict()))
            mirror_opts_cfg = make_optimizers(
                vae=vae,
                pa_encoder=pa_enc,
                pa_predictor=pa_pred,
                world_model=wm_mirror,
                action_predictor=act_mirror,
                kind="adamw",
                tau=40.0,
                time_scale=time_scale,
            )
            bound_mirror = {
                "vae": mirror_opts_cfg["vae"].bind([]),
                "pa_enc": mirror_opts_cfg["pa_enc"].bind([]),
                "pa_pred": mirror_opts_cfg["pa_pred"].bind([]),
                "wm": mirror_opts_cfg["wm"].bind(list(wm_mirror.parameters())),
                "act_pred": mirror_opts_cfg["act_pred"].bind(
                    list(act_mirror.parameters())
                ),
            }
            bound_mirror["wm"].load_state_dict(copy.deepcopy(bound["wm"].state_dict()))
            bound_mirror["act_pred"].load_state_dict(
                copy.deepcopy(bound["act_pred"].state_dict())
            )

            out_k = bp_chunk_step(
                vae=vae,
                pa_encoder=pa_enc,
                pa_predictor=pa_pred,
                world_model=wm,
                action_predictor=act,
                state=state,
                optimizers=bound,
                sample=chunk,
                dt_step=0.1,
                glimpse_micro_batch=3,
            )
            out_m = bp_chunk_step(
                vae=vae,
                pa_encoder=pa_enc,
                pa_predictor=pa_pred,
                world_model=wm_mirror,
                action_predictor=act_mirror,
                state=state_mirror,
                optimizers=bound_mirror,
                sample=chunk,
                dt_step=0.1,
                glimpse_micro_batch=3,
            )
            assert torch.equal(out_k["e_seq"], out_m["e_seq"])
            torch.testing.assert_close(
                out_k["wm_loss"], out_m["wm_loss"], rtol=1e-12, atol=1e-12
            )
            _assert_all_params_close(
                [wm, act], [wm_mirror, act_mirror], rtol=1e-12, atol=1e-12
            )
            _assert_params_unchanged([vae, pa_enc, pa_pred], snaps)

        # Stage 3 actually learned (weights changed from initial).
        for mod, snap0 in zip((wm, act), wm_snap0, strict=True):
            assert any(
                not torch.equal(p, p0)
                for p, p0 in zip(mod.parameters(), snap0, strict=True)
            )

    def test_saccade_pc_freeze_vae_pa_matches_bp_and_resumes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dt_step = 0.1
        s_max = 8
        chunk_size = 4
        tau = default_tau()
        learn_interval = STEPS_PER_BATCH * tau.period

        vae_bp, enc_bp, pred_bp, wm_bp, act_bp = _build_small_models(
            backbone="mingru", no_pa=False, seed=19, dtype=torch.float64
        )
        vae_pc = copy.deepcopy(vae_bp)
        enc_pc = copy.deepcopy(enc_bp)
        pred_pc = copy.deepcopy(pred_bp)
        wm_pc = copy.deepcopy(wm_bp)
        act_pc = copy.deepcopy(act_bp)
        assert enc_bp is not None and pred_bp is not None
        assert enc_pc is not None and pred_pc is not None

        _freeze_modules(vae_bp, enc_bp, pred_bp)
        _freeze_modules(vae_pc, enc_pc, pred_pc)
        snaps_pc = _snapshot_params(vae_pc, enc_pc, pred_pc)

        def _forbid_decode(*_args: Any, **_kwargs: Any) -> Tensor:
            raise AssertionError("vae.decode must not be called when frozen")

        def _forbid_pa_pred(*_args: Any, **_kwargs: Any) -> Tensor:
            raise AssertionError("pa_predictor.forward must not be called when frozen")

        monkeypatch.setattr(vae_pc, "decode", _forbid_decode)
        monkeypatch.setattr(pred_pc, "forward", _forbid_pa_pred)

        opts_bp_cfg = make_optimizers(
            vae=vae_bp,
            pa_encoder=enc_bp,
            pa_predictor=pred_bp,
            world_model=wm_bp,
            action_predictor=act_bp,
            kind="adamw",
            tau=60.0,
            time_scale=float(chunk_size),
        )
        bound_bp = {
            name: opts_bp_cfg[name].bind(
                [p for p in mod.parameters() if p.requires_grad]
            )
            for name, mod in (
                ("vae", vae_bp),
                ("pa_enc", enc_bp),
                ("pa_pred", pred_bp),
                ("wm", wm_bp),
                ("act_pred", act_bp),
            )
        }
        state_bp = BPState.init(wm_bp, s_max=s_max, dtype=torch.float64)

        opts_pc = make_optimizers(
            vae=vae_pc,
            pa_encoder=enc_pc,
            pa_predictor=pred_pc,
            world_model=wm_pc,
            action_predictor=act_pc,
            kind="adamw",
            tau=60.0,
            time_scale=float(chunk_size) * (dt_step / learn_interval),
        )
        net = SaccadePC(
            vae_pc,
            enc_pc,
            pred_pc,
            wm_pc,
            act_pc,
            chunk_size=chunk_size,
            tau=tau,
            optimizers=opts_pc,
            learn_interval=learn_interval,
            s_max=s_max,
            device="cpu",
        )

        # Prepare a second SaccadePC for state_dict resume parity.
        vae_res = copy.deepcopy(vae_pc)
        enc_res = copy.deepcopy(enc_pc)
        pred_res = copy.deepcopy(pred_pc)
        _, _, _, wm_res, act_res = _build_small_models(
            backbone="mingru", no_pa=False, seed=999, dtype=torch.float64
        )
        _freeze_modules(vae_res, enc_res, pred_res)
        opts_res = make_optimizers(
            vae=vae_res,
            pa_encoder=enc_res,
            pa_predictor=pred_res,
            world_model=wm_res,
            action_predictor=act_res,
            kind="adamw",
            tau=60.0,
            time_scale=float(chunk_size) * (dt_step / learn_interval),
        )
        net_res = SaccadePC(
            vae_res,
            enc_res,
            pred_res,
            wm_res,
            act_res,
            chunk_size=chunk_size,
            tau=tau,
            optimizers=opts_res,
            learn_interval=learn_interval,
            s_max=s_max,
            device="cpu",
        )

        chunks = _make_synthetic_chunks(
            chunk_size, 4, seed=205, dtype=torch.float64, s_max=s_max
        )
        saved_state: Any = None

        with mujou.run_manually(net) as run:
            net.warmup(run)
            for idx, chunk in enumerate(chunks):
                bp_out = bp_chunk_step(
                    vae=vae_bp,
                    pa_encoder=enc_bp,
                    pa_predictor=pred_bp,
                    world_model=wm_bp,
                    action_predictor=act_bp,
                    state=state_bp,
                    optimizers=bound_bp,
                    sample=chunk,
                    dt_step=dt_step,
                )
                run.write({net.prev: chunk})
                for _ in range(STEPS_PER_BATCH):
                    run.step(tau.period)

                vs = run.read(net.vae_stats)
                assert net.pa_stats is not None
                ps = run.read(net.pa_stats)
                ws = run.read(net.wm_stats)
                for k in ("elbo", "nll", "kl", "sq"):
                    assert float(vs[k]) == 0.0
                assert float(ps["loss"]) == 0.0
                assert int(ws["n_valid"]) == int(bp_out["n_valid"])
                torch.testing.assert_close(
                    ws["loss"].double(), bp_out["wm_loss"], rtol=1e-6, atol=1e-6
                )
                _assert_params_unchanged([vae_pc, enc_pc, pred_pc], snaps_pc)
                _assert_all_params_close(
                    [wm_pc, act_pc], [wm_bp, act_bp], rtol=1e-10, atol=1e-10
                )
                if idx == 1:
                    saved_state = copy.deepcopy(run.state_dict())

        with mujou.run_manually(net_res, state=saved_state) as run_res:
            for chunk in chunks[2:]:
                run_res.write({net_res.prev: chunk})
                for _ in range(STEPS_PER_BATCH):
                    run_res.step(tau.period)

        for ma, mb in (
            (vae_pc, vae_res),
            (enc_pc, enc_res),
            (pred_pc, pred_res),
            (wm_pc, wm_res),
            (act_pc, act_res),
        ):
            for pa, pb in zip(ma.parameters(), mb.parameters(), strict=True):
                assert torch.equal(pa, pb)
        assert torch.equal(net.wm.ring.b, net_res.wm.ring.b)


@pytest.mark.parametrize("frozen", [False, True])
def test_compiled_pc_step(frozen: bool):
    """Keep Dynamo's process-wide state and native crashes out of other tests."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.saccade.test_pc_net import _compiled_pc_step; "
            f"_compiled_pc_step({frozen})",
        ],
        check=True,
        timeout=300,
    )


def _compiled_pc_step(frozen: bool):
    tau = default_tau()
    learn_interval = STEPS_PER_BATCH * tau.period
    chunk_size = 2
    if frozen:
        dt_step = 0.1
        # compile_model=True (_warmup_compile) must not crash when Stage 1/2 _params are empty.
        vae_c, enc_c, pred_c, wm_c, act_c = _build_small_models(
            backbone="mingru", no_pa=False, seed=23, dtype=torch.float32
        )
        assert enc_c is not None and pred_c is not None
        _freeze_modules(vae_c, enc_c, pred_c)
        snaps_c = _snapshot_params(vae_c, enc_c, pred_c)
        opts_c = make_optimizers(
            vae=vae_c,
            pa_encoder=enc_c,
            pa_predictor=pred_c,
            world_model=wm_c,
            action_predictor=act_c,
            kind="adamw",
            tau=60.0,
            time_scale=2.0 * (dt_step / learn_interval),
        )
        net_c = SaccadePC(
            vae_c,
            enc_c,
            pred_c,
            wm_c,
            act_c,
            chunk_size=2,
            tau=tau,
            optimizers=opts_c,
            learn_interval=learn_interval,
            s_max=4,
            compile_model=True,
            device="cpu",
        )
        chunks_f32 = _make_synthetic_chunks(2, 2, seed=29, dtype=torch.float32, s_max=4)
        with mujou.run_manually(net_c) as run_c:
            net_c.warmup(run_c)
            for chunk in chunks_f32:
                run_c.write({net_c.prev: chunk})
                for _ in range(STEPS_PER_BATCH):
                    run_c.step(tau.period)
            ws_c = run_c.read(net_c.wm_stats)
        assert torch.isfinite(ws_c["loss"])
        _assert_params_unchanged([vae_c, enc_c, pred_c], snaps_c)

        return

    chunks = _make_synthetic_chunks(
        chunk_size, 2, seed=63, dtype=torch.float32, s_max=4
    )
    # Verify compile_model=True matches eager and keeps clean state_dict keys.
    vae_c, enc_c, pred_c, wm_c, act_c = _build_small_models(
        backbone="window_vit", seed=9, dtype=torch.float32, window=4
    )
    vae_ref = copy.deepcopy(vae_c)
    enc_ref = copy.deepcopy(enc_c)
    pred_ref = copy.deepcopy(pred_c)
    wm_ref = copy.deepcopy(wm_c)
    act_ref = copy.deepcopy(act_c)

    opts_ref = make_optimizers(
        vae=vae_ref,
        pa_encoder=enc_ref,
        pa_predictor=pred_ref,
        world_model=wm_ref,
        action_predictor=act_ref,
        time_scale=float(chunk_size) * (0.1 / learn_interval),
    )
    opts_c = make_optimizers(
        vae=vae_c,
        pa_encoder=enc_c,
        pa_predictor=pred_c,
        world_model=wm_c,
        action_predictor=act_c,
        time_scale=float(chunk_size) * (0.1 / learn_interval),
    )
    net_ref = SaccadePC(
        vae_ref,
        enc_ref,
        pred_ref,
        wm_ref,
        act_ref,
        chunk_size=chunk_size,
        tau=tau,
        optimizers=opts_ref,
        learn_interval=learn_interval,
        compile_model=False,
    )
    net_c = SaccadePC(
        vae_c,
        enc_c,
        pred_c,
        wm_c,
        act_c,
        chunk_size=chunk_size,
        tau=tau,
        optimizers=opts_c,
        learn_interval=learn_interval,
        compile_model=True,
    )
    with mujou.run_manually(net_ref) as r_ref, mujou.run_manually(net_c) as r_c:
        r_ref.step(tau.period)
        r_c.step(tau.period)
        for chunk in chunks:
            r_ref.write({net_ref.prev: chunk})
            r_c.write({net_c.prev: chunk})
            for _ in range(STEPS_PER_BATCH):
                r_ref.step(tau.period)
                r_c.step(tau.period)
        ws_ref = r_ref.read(net_ref.wm_stats)
        ws_c = r_c.read(net_c.wm_stats)

    assert torch.isfinite(ws_c["loss"])
    torch.testing.assert_close(ws_c["loss"], ws_ref["loss"], rtol=1e-5, atol=1e-5)
    for mod in (vae_c, enc_c, pred_c, wm_c, act_c):
        assert mod is not None
        assert not any("_orig_mod" in k for k in mod.state_dict())
