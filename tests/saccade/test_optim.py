"""Theoretical oracle tests for ``exp.saccade.optim`` (muP multipliers,
``TimeScaled`` / ``ScaledLR`` ODE equivalence, and ``state_dict`` resume).
"""

import ast
import copy
import math
import subprocess
import sys
from pathlib import Path

import mujou.pc as pc
import pytest
import torch
from torch import nn

from exp.lib.mingru import ResidualMinGRU
from exp.lib.optim import ScaledLR, StepAdamW, Warmup
from exp.saccade.optim import (
    DEFAULT_TAU,
    DEFAULT_TAU_M,
    DEFAULT_TAU_V,
    ScaledStepOptimizer,
    make_optimizers,
    make_pretrain_optimizers,
    mup_mults,
)
from exp.saccade.pa import (
    ENC_WIDTH,
    HybridNormBlock,
    PAEncoder,
    PAPredictor,
    build_pa,
)
from exp.saccade.vae import TOKEN_DIM, PatchVAE, build_vae
from exp.saccade.world_model import (
    BELIEF_DIM,
    CausalWindowViT,
    SpatialSlotMinGRU,
    StatefulMinGRUStack,
    build_world_model,
)


class TestMupMults:
    def test_covers_all_model_variants_and_exact_values(self):
        vae = build_vae(seed=0)
        enc, pred = build_pa(seed=0, depth=2)
        wm_gru, act_pred = build_world_model("mingru", seed=0)
        wm_vit, _ = build_world_model("window_vit", seed=0)
        wm_nopa, act_nopa = build_world_model(
            "mingru", seed=0, d_in_pa=TOKEN_DIM, target_dim=TOKEN_DIM
        )

        mults_gru = mup_mults(
            vae=vae,
            pa_encoder=enc,
            pa_predictor=pred,
            world_model=wm_gru,
            action_predictor=act_pred,
        )
        k_enc = ENC_WIDTH / 256.0  # 1.5
        k_wm = BELIEF_DIM / 256.0  # 2.0

        # PatchVAE: all 1.0
        for p in vae.parameters():
            assert mults_gru[p] == 1.0

        # PAEncoder: embed/norms/biases = 1.0, block weights = 1 / k_enc
        assert mults_gru[enc.embed.proj.weight] == 1.0
        assert enc.embed.mask_token is not None
        assert mults_gru[enc.embed.mask_token] == 1.0
        for blk in enc.blocks:
            assert isinstance(blk, HybridNormBlock)
            for lin in (blk.qkv, blk.proj, blk.fc1, blk.fc2):
                assert mults_gru[lin.weight] == pytest.approx(1.0 / k_enc)
                assert mults_gru[lin.bias] == 1.0
            for norm in (blk.q_norm, blk.k_norm, blk.v_norm, blk.ffn_norm):
                assert norm.weight is not None
                assert mults_gru[norm.weight] == 1.0

        # PAPredictor: embed.weight = 1 / k_enc, everything else = 1.0
        assert mults_gru[pred.embed.weight] == pytest.approx(1.0 / k_enc)
        assert mults_gru[pred.embed.bias] == 1.0
        assert mults_gru[pred.mask_token] == 1.0
        assert mults_gru[pred.out.weight] == 1.0
        for blk in pred.blocks:
            for p in blk.parameters():
                assert mults_gru[p] == 1.0

        # StatefulMinGRUStack: entry_conv & first = 1.0, rest weights = 1 / k_wm
        assert isinstance(wm_gru, StatefulMinGRUStack)
        for p in wm_gru.entry_conv.parameters():
            assert mults_gru[p] == 1.0
        for p in wm_gru.first.parameters():
            assert mults_gru[p] == 1.0
        for layer in wm_gru.rest:
            assert isinstance(layer, ResidualMinGRU)
            assert mults_gru[layer.cell.gate.weight] == pytest.approx(1.0 / k_wm)
            assert mults_gru[layer.cell.gate.bias] == 1.0
            assert mults_gru[layer.cell.candidate.weight] == pytest.approx(1.0 / k_wm)
            assert mults_gru[layer.cell.candidate.bias] == 1.0

        # ActionPredictor: mem_proj.weight = 1 / k_wm, rest = 1.0
        assert mults_gru[act_pred.mem_proj.weight] == pytest.approx(1.0 / k_wm)
        assert mults_gru[act_pred.mem_proj.bias] == 1.0
        assert mults_gru[act_pred.query_base] == 1.0
        assert mults_gru[act_pred.out.weight] == 1.0
        for p in act_pred.block.parameters():
            assert mults_gru[p] == 1.0

        # CausalWindowViT: entry_conv & in_proj.weight = 1.0, block weights & out_proj = 1 / k_vit
        mults_vit = mup_mults(world_model=wm_vit)
        assert isinstance(wm_vit, CausalWindowViT)
        for p in wm_vit.entry_conv.parameters():
            assert mults_vit[p] == 1.0
        assert mults_vit[wm_vit.in_proj.weight] == 1.0
        assert mults_vit[wm_vit.in_proj.bias] == 1.0
        assert mults_vit[wm_vit.out_proj.weight] == pytest.approx(1.0 / k_enc)
        assert mults_vit[wm_vit.out_proj.bias] == 1.0
        for blk in wm_vit.blocks:
            assert isinstance(blk, HybridNormBlock)
            for lin in (blk.qkv, blk.proj, blk.fc1, blk.fc2):
                assert mults_vit[lin.weight] == pytest.approx(1.0 / k_enc)
                assert mults_vit[lin.bias] == 1.0

        # no_pa StatefulMinGRUStack (d_in_pa=32) & ActionPredictor (target_dim=32)
        mults_nopa = mup_mults(vae=vae, world_model=wm_nopa, action_predictor=act_nopa)
        assert isinstance(wm_nopa, StatefulMinGRUStack)
        for p in wm_nopa.entry_conv.parameters():
            assert mults_nopa[p] == 1.0
        for p in wm_nopa.first.parameters():
            assert mults_nopa[p] == 1.0
        for layer in wm_nopa.rest:
            assert isinstance(layer, ResidualMinGRU)
            assert mults_nopa[layer.cell.gate.weight] == pytest.approx(1.0 / k_wm)
        assert mults_nopa[act_nopa.mem_proj.weight] == pytest.approx(1.0 / k_wm)

    def test_spatial_slot_and_slot_action_predictor_mults_and_coverage(self):
        vae = build_vae(seed=0)
        enc, pred = build_pa(seed=0, depth=1)
        wm_slot, act_slot = build_world_model(
            "spatial_slot",
            seed=0,
            d_in_pa=ENC_WIDTH,
            mem_grid=4,
            d_slot=128,
            entry_hidden=512,
        )
        assert isinstance(wm_slot, SpatialSlotMinGRU)
        mults = mup_mults(
            vae=vae,
            pa_encoder=enc,
            pa_predictor=pred,
            world_model=wm_slot,
            action_predictor=act_slot,
        )
        all_params = [
            p for mod in (vae, enc, pred, wm_slot, act_slot) for p in mod.parameters()
        ]
        assert all(p in mults for p in all_params)

        k_entry = 512 / 256.0  # 2.0
        k_slot = 128 / 64.0  # 2.0
        for p in wm_slot.entry_conv.parameters():
            assert mults[p] == 1.0
        assert mults[wm_slot.entry_fc.weight] == 1.0
        assert mults[wm_slot.entry_fc.bias] == 1.0
        assert mults[wm_slot.slot_mix.weight] == pytest.approx(1.0 / k_entry)
        assert mults[wm_slot.slot_mix.bias] == 1.0
        assert mults[wm_slot.slot_emb] == 1.0
        assert mults[wm_slot.first.gate.weight] == pytest.approx(1.0 / k_slot)
        assert mults[wm_slot.first.gate.bias] == 1.0
        assert mults[wm_slot.first.candidate.weight] == pytest.approx(1.0 / k_slot)
        assert mults[wm_slot.first.candidate.bias] == 1.0
        for layer in wm_slot.rest:
            assert isinstance(layer, ResidualMinGRU)
            assert mults[layer.cell.gate.weight] == pytest.approx(1.0 / k_slot)
            assert mults[layer.cell.gate.bias] == 1.0
            assert mults[layer.cell.candidate.weight] == pytest.approx(1.0 / k_slot)
            assert mults[layer.cell.candidate.bias] == 1.0

        assert mults[act_slot.mem_proj.weight] == pytest.approx(1.0 / k_slot)
        assert mults[act_slot.mem_proj.bias] == 1.0
        assert mults[act_slot.out.weight] == 1.0

        # no_pa SpatialSlotMinGRU (d_in_pa=32)
        wm_nopa, act_nopa = build_world_model(
            "spatial_slot",
            seed=1,
            d_in_pa=TOKEN_DIM,
            target_dim=TOKEN_DIM,
            mem_grid=2,
            d_slot=64,
            entry_hidden=256,
        )
        assert isinstance(wm_nopa, SpatialSlotMinGRU)
        mults_nopa = mup_mults(vae=vae, world_model=wm_nopa, action_predictor=act_nopa)
        assert mults_nopa[wm_nopa.slot_mix.weight] == 1.0
        assert mults_nopa[act_nopa.mem_proj.weight] == 1.0

    def test_raises_on_missing_parameter_or_width_mismatch(self):
        vae = PatchVAE()
        vae.register_parameter("extra_param", nn.Parameter(torch.zeros(4)))
        with pytest.raises(ValueError, match="missing muP multiplier"):
            mup_mults(vae=vae)

        enc = PAEncoder(width=128, heads=2, depth=1)
        pred = PAPredictor(width_in=256, dim=64, heads=2, depth=1)
        with pytest.raises(ValueError, match="width"):
            mup_mults(pa_encoder=enc, pa_predictor=pred)

    def test_mingru_entry_mlp_prenorm_and_scaled_action_predictor_mults(self):
        wm, act = build_world_model(
            "mingru",
            seed=0,
            d_belief=1024,
            entry_hidden=512,
            entry_mlp=True,
            pre_norm=True,
            act_pred_width=512,
            act_pred_heads=8,
            act_pred_depth=3,
            param="mup",
        )
        assert isinstance(wm, StatefulMinGRUStack)
        assert wm.entry_mlp is not None
        assert wm.norms is not None and wm.out_norm is not None

        mults = mup_mults(world_model=wm, action_predictor=act)
        all_params = [p for mod in (wm, act) for p in mod.parameters()]
        assert all(p in mults for p in all_params)

        k_entry = 512.0 / 256.0  # 2.0
        k_wm = 1024.0 / 256.0  # 4.0
        k_pred = 512.0 / 256.0  # 2.0

        for p in wm.entry_conv.parameters():
            assert mults[p] == 1.0
        assert mults[wm.entry_mlp[0].weight] == 1.0  # type: ignore[index]
        assert mults[wm.entry_mlp[0].bias] == 1.0  # type: ignore[index]
        assert mults[wm.entry_mlp[2].weight] == pytest.approx(1.0 / k_entry)  # type: ignore[index]
        assert mults[wm.entry_mlp[2].bias] == 1.0  # type: ignore[index]
        assert mults[wm.first.gate.weight] == pytest.approx(1.0 / k_entry)
        assert mults[wm.first.gate.bias] == 1.0
        assert mults[wm.first.candidate.weight] == pytest.approx(1.0 / k_entry)
        assert mults[wm.first.candidate.bias] == 1.0
        for norm in wm.norms:
            assert norm.weight is not None  # type: ignore[union-attr]
            assert mults[norm.weight] == 1.0  # type: ignore[index]
        assert wm.out_norm.weight is not None
        assert mults[wm.out_norm.weight] == 1.0
        for layer in wm.rest:
            assert isinstance(layer, ResidualMinGRU)
            assert mults[layer.cell.gate.weight] == pytest.approx(1.0 / k_wm)
            assert mults[layer.cell.gate.bias] == 1.0
            assert mults[layer.cell.candidate.weight] == pytest.approx(1.0 / k_wm)
            assert mults[layer.cell.candidate.bias] == 1.0

        assert mults[act.mem_proj.weight] == pytest.approx(1.0 / k_wm)
        assert mults[act.mem_proj.bias] == 1.0
        assert mults[act.query_base] == 1.0
        assert mults[act.cond_mlp[0].weight] == 1.0  # type: ignore[index]
        assert mults[act.cond_mlp[0].bias] == 1.0  # type: ignore[index]
        assert mults[act.cond_mlp[2].weight] == pytest.approx(1.0 / k_pred)  # type: ignore[index]
        assert mults[act.cond_mlp[2].bias] == 1.0  # type: ignore[index]
        assert len(act.extra_blocks) == 2
        for blk in (act.block, *act.extra_blocks):
            for sub in blk.modules():
                if isinstance(sub, nn.Linear):
                    assert mults[sub.weight] == pytest.approx(1.0 / k_pred)
                    if sub.bias is not None:
                        assert mults[sub.bias] == 1.0
                elif isinstance(sub, nn.LayerNorm):
                    if sub.weight is not None:
                        assert mults[sub.weight] == 1.0
                    if sub.bias is not None:
                        assert mults[sub.bias] == 1.0
        for p in act.norm_out.parameters():
            assert mults[p] == 1.0
        assert mults[act.out.weight] == pytest.approx(1.0 / k_pred)
        assert mults[act.out.bias] == 1.0

        # pre_norm=True without entry_mlp keeps first at 1.0; k_pred=1 parity at width=256.
        wm_no_mlp, act_w256 = build_world_model(
            "mingru",
            seed=1,
            d_belief=512,
            entry_mlp=False,
            pre_norm=True,
            act_pred_width=256,
            act_pred_heads=4,
            act_pred_depth=3,
        )
        assert isinstance(wm_no_mlp, StatefulMinGRUStack)
        mults_2 = mup_mults(world_model=wm_no_mlp, action_predictor=act_w256)
        assert mults_2[wm_no_mlp.first.gate.weight] == 1.0
        assert mults_2[wm_no_mlp.first.candidate.weight] == 1.0
        assert mults_2[act_w256.cond_mlp[2].weight] == 1.0  # type: ignore[index]
        assert mults_2[act_w256.out.weight] == 1.0
        for blk in (act_w256.block, *act_w256.extra_blocks):
            for p in blk.parameters():
                assert mults_2[p] == 1.0


class TestTimeScaledODEAndResume:
    @pytest.mark.parametrize("kind", ["rmsprop", "adamw"])
    def test_timescaled_ode_equivalence_and_state_dict_resume(self, kind: str):

        vae_a = build_vae(seed=1).double()
        enc_a, pred_a = build_pa(
            seed=1, width=128, heads=2, depth=1, pred_width=64, pred_heads=2
        )
        enc_a, pred_a = enc_a.double(), pred_a.double()
        wm_a, act_a = build_world_model(
            "mingru", seed=1, d_in_pa=128, d_belief=128, target_dim=128
        )
        wm_a, act_a = wm_a.double(), act_a.double()

        vae_b = copy.deepcopy(vae_a)
        enc_b, pred_b = copy.deepcopy(enc_a), copy.deepcopy(pred_a)
        wm_b, act_b = copy.deepcopy(wm_a), copy.deepcopy(act_a)

        scale_c = 10.0
        dt = 0.1
        opts_a = make_optimizers(
            vae=vae_a,
            pa_encoder=enc_a,
            pa_predictor=pred_a,
            world_model=wm_a,
            action_predictor=act_a,
            kind=kind,
            tau=100.0,
            tau_m=DEFAULT_TAU_M,
            tau_v=DEFAULT_TAU_V,
            time_scale=1.0,
        )
        opts_b = make_optimizers(
            vae=vae_b,
            pa_encoder=enc_b,
            pa_predictor=pred_b,
            world_model=wm_b,
            action_predictor=act_b,
            kind=kind,
            tau=100.0,
            tau_m=DEFAULT_TAU_M,
            tau_v=DEFAULT_TAU_V,
            time_scale=scale_c,
        )

        # Constant synthetic gradients: 10 steps of dt at scale=1 vs 1 step of dt at scale=10.
        gen = torch.Generator().manual_seed(7)
        for key, mod_a, mod_b in (
            ("vae", vae_a, vae_b),
            ("pa_enc", enc_a, enc_b),
            ("pa_pred", pred_a, pred_b),
            ("wm", wm_a, wm_b),
            ("act_pred", act_a, act_b),
        ):
            pa_list = list(mod_a.parameters())
            pb_list = list(mod_b.parameters())
            grads = [
                torch.randn(p.shape, generator=gen, dtype=torch.float64)
                for p in pa_list
            ]
            bound_a = opts_a[key].bind(pa_list)
            bound_b = opts_b[key].bind(pb_list)

            for _ in range(int(scale_c)):
                bound_a.step_(grads, dt)
            bound_b.step_(grads, dt)

            for pa, pb in zip(pa_list, pb_list, strict=True):
                torch.testing.assert_close(pb, pa, rtol=1e-13, atol=1e-13)

            # Verify state_dict round-trip resumes bit-for-bit.
            saved = copy.deepcopy(bound_b.state_dict())
            vae_c, enc_c, pred_c, wm_c, act_c = copy.deepcopy(
                (vae_b, enc_b, pred_b, wm_b, act_b)
            )
            opts_c = make_optimizers(
                vae=vae_c,
                pa_encoder=enc_c,
                pa_predictor=pred_c,
                world_model=wm_c,
                action_predictor=act_c,
                kind=kind,
                tau=100.0,
                tau_m=DEFAULT_TAU_M,
                tau_v=DEFAULT_TAU_V,
                time_scale=scale_c,
            )
            mod_c = {
                "vae": vae_c,
                "pa_enc": enc_c,
                "pa_pred": pred_c,
                "wm": wm_c,
                "act_pred": act_c,
            }[key]
            pc_params = list(mod_c.parameters())
            bound_c = opts_c[key].bind(pc_params)
            bound_c.load_state_dict(saved)
            grads_2 = [
                torch.randn(p.shape, generator=gen, dtype=torch.float64)
                for p in pb_list
            ]
            bound_b.step_(grads_2, dt)
            bound_c.step_(grads_2, dt)
            for pb, pc_p in zip(pb_list, pc_params, strict=True):
                torch.testing.assert_close(pb, pc_p, rtol=0, atol=0)
            assert (
                bound_b.state_dict()[
                    "c_v" if "c_v" in bound_b.state_dict() else "groups"
                ]
                is not None
            )

    def test_make_optimizers_keeps_torch_dynamo_unloaded_in_fresh_process(self):
        optim_src = Path(__file__).resolve().parents[2] / "exp" / "saccade" / "optim.py"
        tree = ast.parse(optim_src.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(
                    not alias.name.startswith("torch.optim") for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("torch.optim")

        code = "\n".join(
            [
                "import sys, torch",
                "from exp.lib.provenance import assert_free_threaded",
                "from exp.saccade.optim import make_optimizers",
                "from exp.saccade.vae import build_vae",
                "from exp.saccade.pa import build_pa",
                "from exp.saccade.world_model import build_world_model",
                "vae = build_vae(seed=0, width=8)",
                "enc, pred = build_pa(seed=0, width=64, heads=2, depth=1, pred_width=32, pred_heads=2)",
                "wm, act = build_world_model('mingru', seed=0, d_in_pa=64, d_belief=32)",
                "for kind in ('rmsprop', 'adamw'):",
                "    opts = make_optimizers(vae=vae, pa_encoder=enc, pa_predictor=pred, world_model=wm, action_predictor=act, kind=kind, time_scale=2.0)",
                "    b = opts['wm'].bind(list(wm.parameters()))",
                "    b.step_([torch.ones_like(p) for p in wm.parameters()], 0.1)",
                "assert 'torch._dynamo' not in sys.modules, 'torch._dynamo loaded'",
                "assert_free_threaded('optim_subprocess')",
            ]
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"stderr: {res.stderr}\nstdout: {res.stdout}"

    def test_make_optimizers_defaults_stage_taus_and_state_dict_resume(self):
        vae = build_vae(seed=2).double()
        wm, act = build_world_model(
            "window_vit", seed=2, d_in_pa=TOKEN_DIM, d_belief=128, target_dim=TOKEN_DIM
        )
        wm, act = wm.double(), act.double()

        opts = make_optimizers(
            vae=vae,
            world_model=wm,
            action_predictor=act,
            vae_tau=DEFAULT_TAU,
            wm_tau=50.0,
            time_scale=4.0,
        )
        assert set(opts) == {"vae", "wm", "act_pred"}
        assert isinstance(opts["wm"], pc.optim.TimeScaled)

        # Resume bit-exactness across two fresh modules.
        wm_copy = copy.deepcopy(wm)
        opts_b = make_optimizers(
            vae=build_vae(seed=2).double(),
            world_model=wm_copy,
            action_predictor=copy.deepcopy(act),
            vae_tau=DEFAULT_TAU,
            wm_tau=50.0,
            time_scale=4.0,
        )
        bound_a = opts["wm"].bind(list(wm.parameters()))
        bound_b = opts_b["wm"].bind(list(wm_copy.parameters()))

        gen = torch.Generator().manual_seed(11)
        g1 = [
            torch.randn(p.shape, generator=gen, dtype=torch.float64)
            for p in wm.parameters()
        ]
        g2 = [
            torch.randn(p.shape, generator=gen, dtype=torch.float64)
            for p in wm.parameters()
        ]
        bound_a.step_(g1, 0.1)
        saved = copy.deepcopy(bound_a.state_dict())
        for p_dst, p_src in zip(wm_copy.parameters(), wm.parameters(), strict=True):
            with torch.no_grad():
                p_dst.copy_(p_src)
        bound_b.load_state_dict(saved)

        bound_a.step_(g2, 0.1)
        bound_b.step_(g2, 0.1)
        for p_a, p_b in zip(wm.parameters(), wm_copy.parameters(), strict=True):
            assert torch.equal(p_a, p_b)


def _warmup_integral(t0: float, dt: float, duration: float) -> float:
    """Exact integral int_{t0}^{t0+dt} min(1, s / duration) ds."""

    def _antideriv(t: float) -> float:
        return t * t / (2.0 * duration) if t <= duration else t - duration / 2.0

    return _antideriv(t0 + dt) - _antideriv(t0)


class TestWarmupAndPretrainOptimizers:
    def test_make_optimizers_independent_vae_pa_warmup_oracle_and_zero_compat(self):
        vae_a = build_vae(seed=3).double()
        enc_a, pred_a = build_pa(
            seed=3, width=64, heads=2, depth=1, pred_width=32, pred_heads=2
        )
        enc_a, pred_a = enc_a.double(), pred_a.double()
        wm_a, act_a = build_world_model(
            "mingru", seed=3, d_in_pa=64, d_belief=64, target_dim=64
        )
        wm_a, act_a = wm_a.double(), act_a.double()

        vae_b = copy.deepcopy(vae_a)
        enc_b, pred_b = copy.deepcopy(enc_a), copy.deepcopy(pred_a)
        wm_b, act_b = copy.deepcopy(wm_a), copy.deepcopy(act_a)

        vae_warmup_s = 0.5
        pa_warmup_s = 1.2
        opts_warm = make_optimizers(
            vae=vae_a,
            pa_encoder=enc_a,
            pa_predictor=pred_a,
            world_model=wm_a,
            action_predictor=act_a,
            kind="adamw",
            vae_tau=50.0,
            pa_tau=120.0,
            wm_tau=80.0,
            time_scale=2.0,
            vae_warmup_s=vae_warmup_s,
            pa_warmup_s=pa_warmup_s,
        )
        opts_ref = make_optimizers(
            vae=vae_b,
            pa_encoder=enc_b,
            pa_predictor=pred_b,
            world_model=wm_b,
            action_predictor=act_b,
            kind="adamw",
            vae_tau=50.0,
            pa_tau=120.0,
            wm_tau=80.0,
            time_scale=2.0,
            vae_warmup_s=0.0,
            pa_warmup_s=0.0,
        )

        assert isinstance(opts_warm["vae"], pc.optim.TimeScaled)
        assert isinstance(opts_warm["vae"].optimizer, Warmup)
        assert isinstance(opts_warm["vae"].optimizer.inner, ScaledLR)
        assert isinstance(opts_warm["pa_enc"], pc.optim.TimeScaled)
        assert isinstance(opts_warm["pa_enc"].optimizer, Warmup)
        assert isinstance(opts_warm["pa_enc"].optimizer.inner, ScaledLR)
        assert isinstance(opts_warm["pa_pred"], pc.optim.TimeScaled)
        assert isinstance(opts_warm["pa_pred"].optimizer, Warmup)
        assert isinstance(opts_warm["pa_pred"].optimizer.inner, ScaledLR)
        assert isinstance(opts_warm["wm"], pc.optim.TimeScaled)
        assert isinstance(opts_warm["wm"].optimizer, ScaledLR)
        assert isinstance(opts_warm["act_pred"], pc.optim.TimeScaled)
        assert isinstance(opts_warm["act_pred"].optimizer, ScaledLR)
        assert isinstance(opts_ref["vae"], pc.optim.TimeScaled)
        assert isinstance(opts_ref["vae"].optimizer, ScaledLR)

        # Verify Warmup integral oracle on vae vs pa_enc independent ramping.
        gen = torch.Generator().manual_seed(51)
        dts = [
            0.2,
            0.2,
            0.3,
            0.5,
            0.4,
        ]  # t * 2.0 crosses vae_warmup_s=0.5 and pa_warmup_s=1.2
        for key, mod_a, mod_b, warmup_s in (
            ("vae", vae_a, vae_b, vae_warmup_s),
            ("pa_enc", enc_a, enc_b, pa_warmup_s),
        ):
            pa_list = list(mod_a.parameters())
            pb_list = list(mod_b.parameters())
            ba = opts_warm[key].bind(pa_list)
            bb = opts_ref[key].bind(pb_list)
            t = 0.0
            for dt in dts:
                grads = [
                    torch.randn(p.shape, generator=gen, dtype=torch.float64)
                    for p in pa_list
                ]
                ba.step_(grads, dt)
                bb.step_(grads, _warmup_integral(t * 2.0, dt * 2.0, warmup_s) / 2.0)
                t += dt
            for pa, pb in zip(pa_list, pb_list, strict=True):
                torch.testing.assert_close(pa, pb, rtol=1e-13, atol=1e-13)

        # Verify warmup_s=0.0 is bit-identical to default make_optimizers.
        vae_c = copy.deepcopy(vae_b)
        enc_c, pred_c = copy.deepcopy(enc_b), copy.deepcopy(pred_b)
        wm_c, act_c = copy.deepcopy(wm_b), copy.deepcopy(act_b)
        opts_default = make_optimizers(
            vae=vae_c,
            pa_encoder=enc_c,
            pa_predictor=pred_c,
            world_model=wm_c,
            action_predictor=act_c,
            kind="adamw",
            vae_tau=50.0,
            pa_tau=120.0,
            wm_tau=80.0,
            time_scale=2.0,
        )
        assert type(opts_default["vae"]) is type(opts_ref["vae"])
        assert opts_default["vae"] == opts_ref["vae"]

    @pytest.mark.parametrize("regime", ["adamw", "rmsprop", "step_adamw_cosine"])
    def test_make_pretrain_optimizers_roundtrip_and_empty_bind(self, regime: str):
        vae = build_vae(seed=5).double()
        enc, pred = build_pa(
            seed=5, width=128, heads=2, depth=1, pred_width=64, pred_heads=2
        )
        enc, pred = enc.double(), pred.double()

        opts = make_pretrain_optimizers(
            vae=vae,
            pa_encoder=enc,
            pa_predictor=pred,
            pretrain_optim=regime,
            vae_tau=50.0,
            pa_tau=100.0,
            weight_decay=0.01 if regime != "rmsprop" else 0.0,
            time_scale=2.0,
            vae_warmup_s=0.4,
            pa_warmup_s=0.6,
            step_dt=0.2,
            decay_steps=10,
            min_lr=0.1,
            clip=1.0,
        )
        assert set(opts) == {"vae", "pa_enc", "pa_pred"}

        # Empty-parameter bind([]) round-trip for frozen modules.
        for opt in opts.values():
            empty_a = opt.bind([])
            empty_a.step_([], 0.2)
            empty_a.step_([], 0.2)
            saved_empty = copy.deepcopy(empty_a.state_dict())
            empty_b = opt.bind([])
            empty_b.load_state_dict(saved_empty)
            empty_a.step_([], 0.2)
            empty_b.step_([], 0.2)
            assert empty_a.state_dict() == empty_b.state_dict()

        # Full parameter state_dict round-trip resumes bit-exact.
        vae_copy = copy.deepcopy(vae)
        enc_copy, pred_copy = copy.deepcopy(enc), copy.deepcopy(pred)
        opts_copy = make_pretrain_optimizers(
            vae=vae_copy,
            pa_encoder=enc_copy,
            pa_predictor=pred_copy,
            pretrain_optim=regime,
            vae_tau=50.0,
            pa_tau=100.0,
            weight_decay=0.01 if regime != "rmsprop" else 0.0,
            time_scale=2.0,
            vae_warmup_s=0.4,
            pa_warmup_s=0.6,
            step_dt=0.2,
            decay_steps=10,
            min_lr=0.1,
            clip=1.0,
        )

        gen = torch.Generator().manual_seed(61)
        for key, mod_a, mod_b in (
            ("vae", vae, vae_copy),
            ("pa_enc", enc, enc_copy),
            ("pa_pred", pred, pred_copy),
        ):
            pa_list = list(mod_a.parameters())
            pb_list = list(mod_b.parameters())
            ba = opts[key].bind(pa_list)
            bb = opts_copy[key].bind(pb_list)
            g1 = [
                torch.randn(p.shape, generator=gen, dtype=torch.float64)
                for p in pa_list
            ]
            g2 = [
                torch.randn(p.shape, generator=gen, dtype=torch.float64)
                for p in pa_list
            ]
            ba.step_(g1, 0.2)
            saved = copy.deepcopy(ba.state_dict())
            with torch.no_grad():
                for pa, pb in zip(pa_list, pb_list, strict=True):
                    pb.copy_(pa)
            bb.load_state_dict(saved)
            ba.step_(g2, 0.2)
            bb.step_(g2, 0.2)
            for pa, pb in zip(pa_list, pb_list, strict=True):
                assert torch.equal(pa, pb)

    def test_step_adamw_cosine_oracle_and_scaled_step_mup_grouping(self):
        # 1. Exact cosine schedule & scalar AdamW step oracle
        lr = 0.02
        min_lr = 0.1
        warmup_steps = 2
        decay_steps = 6
        b1, b2, eps = 0.9, 0.99, 1e-8
        sched = StepAdamW(
            lr=lr,
            betas=(b1, b2),
            eps=eps,
            weight_decay=0.0,
            warmup_steps=warmup_steps,
            decay="cosine",
            decay_steps=decay_steps,
            min_lr=min_lr,
        )
        assert sched.lr_at(1) == pytest.approx(lr * 0.5, rel=0, abs=1e-15)
        assert sched.lr_at(2) == pytest.approx(lr, rel=0, abs=1e-15)
        assert sched.lr_at(4) == pytest.approx(
            lr * (min_lr + (1.0 - min_lr) * 0.5), rel=0, abs=1e-15
        )
        assert sched.lr_at(6) == pytest.approx(lr * min_lr, rel=0, abs=1e-15)
        assert sched.lr_at(9) == pytest.approx(lr * min_lr, rel=0, abs=1e-15)

        p = torch.tensor([3.0], dtype=torch.float64)
        bound = sched.bind([p])
        m, v, w = 0.0, 0.0, 3.0
        grads = [0.5, -0.25, 1.0, 0.1, -0.8, 0.2, 0.4]
        for step_idx, g_val in enumerate(grads, start=1):
            bound.step_([torch.tensor([g_val], dtype=torch.float64)], 0.1)
            m = b1 * m + (1.0 - b1) * g_val
            v = b2 * v + (1.0 - b2) * (g_val * g_val)
            m_hat = m / (1.0 - b1**step_idx)
            v_hat = v / (1.0 - b2**step_idx)
            if step_idx <= warmup_steps:
                eta = lr * step_idx / warmup_steps
            else:
                prog = min(
                    1.0, (step_idx - warmup_steps) / (decay_steps - warmup_steps)
                )
                low = min_lr * lr
                eta = low + (lr - low) * 0.5 * (1.0 + math.cos(math.pi * prog))
            w -= eta * m_hat / (math.sqrt(v_hat) + eps)
            assert abs(float(p.item()) - w) < 1e-14

        # 2. ScaledStepOptimizer + mup_mults matches per-group StepAdamW bit-identically
        vae = build_vae(seed=8).double()
        enc, pred = build_pa(
            seed=8, width=512, heads=4, depth=1, pred_width=64, pred_heads=2
        )
        enc, pred = enc.double(), pred.double()
        enc_ref = copy.deepcopy(enc)

        opts = make_pretrain_optimizers(
            vae=vae,
            pa_encoder=enc,
            pa_predictor=pred,
            pretrain_optim="step_adamw_cosine",
            lr=0.002,
            weight_decay=0.05,
            decay_steps=8,
            min_lr=0.1,
            vae_warmup_steps=2,
            pa_warmup_steps=2,
            clip=1.0,
        )
        assert isinstance(opts["pa_enc"], ScaledStepOptimizer)
        enc_params = list(enc.parameters())
        bound_grouped = opts["pa_enc"].bind(enc_params)

        mults = mup_mults(pa_encoder=enc_ref)
        by_mult: dict[float, list[torch.Tensor]] = {}
        for param in enc_ref.parameters():
            by_mult.setdefault(mults[param], []).append(param)
        assert len(by_mult) > 1
        ref_groups: list[tuple[list[torch.Tensor], pc.optim.BoundOptimizer]] = []
        for s, grp_params in by_mult.items():
            base = StepAdamW(
                lr=0.002 * s,
                weight_decay=0.05,
                warmup_steps=2,
                decay="cosine",
                decay_steps=8,
                min_lr=0.1,
                clip=0.0,
            )
            ref_groups.append((grp_params, base.bind(grp_params)))

        gen = torch.Generator().manual_seed(71)
        for _ in range(5):
            grads = [
                torch.randn(param.shape, generator=gen, dtype=torch.float64)
                for param in enc_params
            ]
            norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(g) for g in grads])
            )
            coef = (1.0 / (norm + 1e-6)).clamp(max=1.0)
            clipped = [g * coef.to(g) for g in grads]
            grad_by_idx = {
                id(p_ref): g
                for p_ref, g in zip(enc_ref.parameters(), clipped, strict=True)
            }
            bound_grouped.step_(grads, 0.1)
            for grp_params, grp_bound in ref_groups:
                grp_bound.step_([grad_by_idx[id(pr)] for pr in grp_params], 0.1)
            for p_a, p_b in zip(enc.parameters(), enc_ref.parameters(), strict=True):
                assert torch.equal(p_a, p_b)

    def test_empty_param_bind_for_scaled_lr_warmup_and_scaled_step(self):
        p_dummy = torch.zeros(2, 2)
        scaled_lr = ScaledLR(
            inner=pc.optim.AdamW(tau=100.0, tau_m=DEFAULT_TAU_M, tau_v=DEFAULT_TAU_V),
            scale={p_dummy: 2.0},
        )
        warm_lr = Warmup(inner=scaled_lr, seconds=1.0)
        step_opt = ScaledStepOptimizer(
            inner=StepAdamW(lr=1e-3, decay="cosine", decay_steps=5),
            scale={p_dummy: 0.5},
        )
        for opt in (scaled_lr, warm_lr, step_opt):
            b1 = opt.bind([])
            b1.step_([], 0.1)
            saved = copy.deepcopy(b1.state_dict())
            b2 = opt.bind([])
            b2.load_state_dict(saved)
            b1.step_([], 0.1)
            b2.step_([], 0.1)
            assert b1.state_dict() == b2.state_dict()

    def test_step_adamw_cosine_warmup_steps_scales_by_time_scale(self):
        vae = build_vae(seed=9)
        enc, pred = build_pa(
            seed=9, width=64, heads=2, depth=1, pred_width=32, pred_heads=2
        )
        opts = make_pretrain_optimizers(
            vae=vae,
            pa_encoder=enc,
            pa_predictor=pred,
            pretrain_optim="step_adamw_cosine",
            time_scale=2.0,
            step_dt=0.1,
            vae_warmup_s=0.4,
            decay_steps=10,
        )
        vae_opt = opts["vae"]
        assert isinstance(vae_opt, ScaledStepOptimizer)
        assert vae_opt.inner.warmup_steps == round(0.4 / (0.1 * 2.0)) == 2

    def test_scaled_step_optimizer_global_clip_matches_unpartitioned_norm(self):
        # Two parameters in distinct muP scale groups must share a single global
        # L2 clip norm rather than clipping each group independently.
        p1 = torch.zeros(2, 2, dtype=torch.float64)
        p2 = torch.zeros(2, 2, dtype=torch.float64)
        p1_ref = p1.clone()
        p2_ref = p2.clone()
        clip_val = 1.0
        opt = ScaledStepOptimizer(
            inner=StepAdamW(lr=1e-2, weight_decay=0.0, clip=clip_val),
            scale={p1: 1.0, p2: 0.5},
        )
        bound = opt.bind([p1, p2])

        g1 = torch.full((2, 2), 3.0, dtype=torch.float64)
        g2 = torch.full((2, 2), 4.0, dtype=torch.float64)
        total_norm = (g1.pow(2).sum() + g2.pow(2).sum()).sqrt()
        coef = min(1.0, float(clip_val / (total_norm + 1e-6)))
        bound.step_([g1, g2], 0.1)

        ref1 = StepAdamW(lr=1e-2, weight_decay=0.0, clip=0.0).bind([p1_ref])
        ref2 = StepAdamW(lr=5e-3, weight_decay=0.0, clip=0.0).bind([p2_ref])
        ref1.step_([g1 * coef], 0.1)
        ref2.step_([g2 * coef], 0.1)
        torch.testing.assert_close(p1, p1_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(p2, p2_ref, rtol=1e-6, atol=1e-6)
