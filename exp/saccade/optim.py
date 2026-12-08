r"""Time-constant optimizers (RMSProp / AdamW + TimeScaled) and muP learning-rate
multipliers (``ScaledLR``) for ``exp/saccade``.

Uses ``mujou.pc.optim`` exclusively — never imports ``torch.optim`` (which would
import ``torch._dynamo`` and re-enable the GIL under Python 3.14t).
"""

import math
from collections.abc import Mapping
from typing import Literal, overload

from mujou.pc.optim import AdamW, Optimizer, RMSProp, TimeScaled
from torch import Tensor, nn

from exp.lib.optim import ScaledLR
from exp.saccade.pa import (
    BASE_WIDTH as PA_BASE_WIDTH,
    HybridNormBlock,
    PAEncoder,
    PAPredictor,
)
from exp.saccade.vae import PatchVAE
from exp.saccade.world_model import (
    _SLOT_BASE_WIDTH as SLOT_BASE_WIDTH,
    _WM_BASE_WIDTH as WM_BASE_WIDTH,
    ActionPredictor,
    CausalWindowViT,
    SpatialSlotMinGRU,
    StatefulMinGRUStack,
    WorldModel,
)

__all__ = [
    "DEFAULT_TAU",
    "DEFAULT_TAU_M",
    "DEFAULT_TAU_V",
    "OPTIMIZER_KINDS",
    "PARAM_MODES",
    "make_optimizers",
    "mup_mults",
]

DEFAULT_TAU = 1e5
DEFAULT_TAU_M = 80.0
DEFAULT_TAU_V = 300.0
DEFAULT_EPS = 1e-8
OPTIMIZER_KINDS = ("rmsprop", "adamw")
PARAM_MODES = ("mup", "sp")


def _set_mult(out: dict[Tensor, float], param: Tensor, mult: float) -> None:
    prev = out.setdefault(param, mult)
    if prev != mult:
        raise ValueError(
            f"shared parameter of shape {tuple(param.shape)} has conflicting multipliers "
            f"{prev} and {mult}"
        )


def _add_vae_mults(out: dict[Tensor, float], vae: PatchVAE) -> None:
    """Assign 1.0 to all parameters of fixed-width ``PatchVAE``."""
    for mod in (vae.encoder, vae.decoder):
        for p in mod.parameters():
            _set_mult(out, p, 1.0)
    _set_mult(out, vae.log_sigma, 1.0)


def _add_pa_encoder_mults(
    out: dict[Tensor, float],
    encoder: PAEncoder,
    *,
    base_width: int,
) -> float:
    """Assign muP LR multipliers for ``PAEncoder`` and return ``k_enc = width / base_width``."""
    k_enc = encoder.width / base_width
    hidden_mult = 1.0 / k_enc

    _set_mult(out, encoder.embed.proj.weight, 1.0)
    if encoder.embed.proj.bias is not None:
        _set_mult(out, encoder.embed.proj.bias, 1.0)
    if encoder.embed.mask_token is not None:
        _set_mult(out, encoder.embed.mask_token, 1.0)

    for block in encoder.blocks:
        if not isinstance(block, HybridNormBlock):
            raise ValueError(
                f"expected HybridNormBlock in PAEncoder, got {type(block).__name__}"
            )
        for lin in (block.qkv, block.proj, block.fc1, block.fc2):
            _set_mult(out, lin.weight, hidden_mult)
            if lin.bias is not None:
                _set_mult(out, lin.bias, 1.0)
        for norm in (block.q_norm, block.k_norm, block.v_norm, block.ffn_norm):
            if norm.weight is not None:
                _set_mult(out, norm.weight, 1.0)

    return k_enc


def _add_pa_predictor_mults(
    out: dict[Tensor, float],
    predictor: PAPredictor,
    *,
    k_enc: float,
) -> None:
    """Assign muP LR multipliers for fixed-width ``PAPredictor``."""
    _set_mult(out, predictor.embed.weight, 1.0 / k_enc)
    if predictor.embed.bias is not None:
        _set_mult(out, predictor.embed.bias, 1.0)
    _set_mult(out, predictor.mask_token, 1.0)

    for block in predictor.blocks:
        for mod in block.modules():
            if isinstance(mod, nn.Linear):
                _set_mult(out, mod.weight, 1.0)
                if mod.bias is not None:
                    _set_mult(out, mod.bias, 1.0)
            elif isinstance(mod, nn.LayerNorm):
                if mod.weight is not None:
                    _set_mult(out, mod.weight, 1.0)
                if mod.bias is not None:
                    _set_mult(out, mod.bias, 1.0)

    for norm_p in predictor.norm.parameters():
        _set_mult(out, norm_p, 1.0)
    _set_mult(out, predictor.out.weight, 1.0)
    if predictor.out.bias is not None:
        _set_mult(out, predictor.out.bias, 1.0)


def _add_mingru_mults(
    out: dict[Tensor, float],
    wm: StatefulMinGRUStack,
    *,
    base_width: int,
) -> float:
    """Assign muP LR multipliers for ``StatefulMinGRUStack`` (PA or no-PA) and return ``k_wm``."""
    k_wm = wm.d_model / base_width
    hidden_mult = 1.0 / k_wm

    for p in wm.entry_conv.parameters():
        _set_mult(out, p, 1.0)

    if wm.entry_mlp is not None:
        lin0 = wm.entry_mlp[0]
        lin2 = wm.entry_mlp[2]
        if not isinstance(lin0, nn.Linear) or not isinstance(lin2, nn.Linear):
            raise ValueError(
                "expected nn.Linear layers in StatefulMinGRUStack.entry_mlp"
            )
        _set_mult(out, lin0.weight, 1.0)
        if lin0.bias is not None:
            _set_mult(out, lin0.bias, 1.0)
        k_entry = wm.entry_hidden / base_width
        entry_mult = 1.0 / k_entry
        _set_mult(out, lin2.weight, entry_mult)
        if lin2.bias is not None:
            _set_mult(out, lin2.bias, 1.0)
        first_mult = entry_mult
    else:
        # Input layer maps fixed-size 2050-dim entry vector -> d_model.
        first_mult = 1.0

    _set_mult(out, wm.first.gate.weight, first_mult)
    _set_mult(out, wm.first.gate.bias, 1.0)
    _set_mult(out, wm.first.candidate.weight, first_mult)
    _set_mult(out, wm.first.candidate.bias, 1.0)

    if wm.norms is not None:
        for norm in wm.norms:
            if not isinstance(norm, nn.RMSNorm):
                raise ValueError(
                    f"expected RMSNorm in StatefulMinGRUStack.norms, got {type(norm).__name__}"
                )
            if norm.weight is not None:
                _set_mult(out, norm.weight, 1.0)
    if wm.out_norm is not None and wm.out_norm.weight is not None:
        _set_mult(out, wm.out_norm.weight, 1.0)

    # Residual hidden layers map d_model -> d_model.
    for layer in wm.rest:
        cell = getattr(layer, "cell", None)
        if cell is None or not isinstance(cell.gate, nn.Linear):
            raise ValueError(
                f"expected ResidualMinGRU in StatefulMinGRUStack.rest, got {type(layer).__name__}"
            )
        _set_mult(out, cell.gate.weight, hidden_mult)
        _set_mult(out, cell.gate.bias, 1.0)
        _set_mult(out, cell.candidate.weight, hidden_mult)
        _set_mult(out, cell.candidate.bias, 1.0)

    return k_wm


def _add_spatial_slot_mults(
    out: dict[Tensor, float],
    wm: SpatialSlotMinGRU,
    *,
    slot_base_width: int,
    wm_base_width: int,
) -> None:
    """Assign muP LR multipliers for ``SpatialSlotMinGRU``."""
    for p in wm.entry_conv.parameters():
        _set_mult(out, p, 1.0)
    _set_mult(out, wm.entry_fc.weight, 1.0)
    if wm.entry_fc.bias is not None:
        _set_mult(out, wm.entry_fc.bias, 1.0)

    k_entry = wm.entry_hidden / wm_base_width
    _set_mult(out, wm.slot_mix.weight, 1.0 / k_entry)
    if wm.slot_mix.bias is not None:
        _set_mult(out, wm.slot_mix.bias, 1.0)
    _set_mult(out, wm.slot_emb, 1.0)

    k_slot = wm.d_slot / slot_base_width
    slot_mult = 1.0 / k_slot
    _set_mult(out, wm.first.gate.weight, slot_mult)
    _set_mult(out, wm.first.gate.bias, 1.0)
    _set_mult(out, wm.first.candidate.weight, slot_mult)
    _set_mult(out, wm.first.candidate.bias, 1.0)

    for layer in wm.rest:
        cell = getattr(layer, "cell", None)
        if cell is None or not isinstance(cell.gate, nn.Linear):
            raise ValueError(
                f"expected ResidualMinGRU in SpatialSlotMinGRU.rest, got {type(layer).__name__}"
            )
        _set_mult(out, cell.gate.weight, slot_mult)
        _set_mult(out, cell.gate.bias, 1.0)
        _set_mult(out, cell.candidate.weight, slot_mult)
        _set_mult(out, cell.candidate.bias, 1.0)


def _add_window_vit_mults(
    out: dict[Tensor, float],
    vit: CausalWindowViT,
    *,
    base_width: int,
) -> None:
    """Assign muP LR multipliers for ``CausalWindowViT``."""
    k_vit = vit.width / base_width
    hidden_mult = 1.0 / k_vit

    for p in vit.entry_conv.parameters():
        _set_mult(out, p, 1.0)

    _set_mult(out, vit.in_proj.weight, 1.0)
    if vit.in_proj.bias is not None:
        _set_mult(out, vit.in_proj.bias, 1.0)

    for block in vit.blocks:
        if not isinstance(block, HybridNormBlock):
            raise ValueError(
                f"expected HybridNormBlock in CausalWindowViT, got {type(block).__name__}"
            )
        for lin in (block.qkv, block.proj, block.fc1, block.fc2):
            _set_mult(out, lin.weight, hidden_mult)
            if lin.bias is not None:
                _set_mult(out, lin.bias, 1.0)
        for norm in (block.q_norm, block.k_norm, block.v_norm, block.ffn_norm):
            if norm.weight is not None:
                _set_mult(out, norm.weight, 1.0)

    _set_mult(out, vit.out_proj.weight, hidden_mult)
    if vit.out_proj.bias is not None:
        _set_mult(out, vit.out_proj.bias, 1.0)


def _add_action_predictor_mults(
    out: dict[Tensor, float],
    pred: ActionPredictor,
    *,
    wm_base_width: int,
    slot_base_width: int = SLOT_BASE_WIDTH,
) -> None:
    """Assign muP LR multipliers for ``ActionPredictor``."""
    k_mem = (
        pred.slot_dim / slot_base_width
        if pred.slot_dim is not None
        else pred.d_belief / wm_base_width
    )
    k_pred = pred.width / wm_base_width
    pred_mult = 1.0 / k_pred

    _set_mult(out, pred.mem_proj.weight, 1.0 / k_mem)
    if pred.mem_proj.bias is not None:
        _set_mult(out, pred.mem_proj.bias, 1.0)

    _set_mult(out, pred.query_base, 1.0)

    cond0 = pred.cond_mlp[0]
    cond2 = pred.cond_mlp[2]
    if not isinstance(cond0, nn.Linear) or not isinstance(cond2, nn.Linear):
        raise ValueError("expected nn.Linear layers in ActionPredictor.cond_mlp")
    _set_mult(out, cond0.weight, 1.0)
    if cond0.bias is not None:
        _set_mult(out, cond0.bias, 1.0)
    _set_mult(out, cond2.weight, pred_mult)
    if cond2.bias is not None:
        _set_mult(out, cond2.bias, 1.0)

    for blk in (pred.block, *pred.extra_blocks):
        for sub in blk.modules():
            if isinstance(sub, nn.Linear):
                _set_mult(out, sub.weight, pred_mult)
                if sub.bias is not None:
                    _set_mult(out, sub.bias, 1.0)
            elif isinstance(sub, nn.LayerNorm):
                if sub.weight is not None:
                    _set_mult(out, sub.weight, 1.0)
                if sub.bias is not None:
                    _set_mult(out, sub.bias, 1.0)

    for p in pred.norm_out.parameters():
        _set_mult(out, p, 1.0)
    _set_mult(out, pred.out.weight, pred_mult)
    if pred.out.bias is not None:
        _set_mult(out, pred.out.bias, 1.0)


def mup_mults(
    vae: PatchVAE | None = None,
    pa_encoder: PAEncoder | None = None,
    pa_predictor: PAPredictor | None = None,
    world_model: WorldModel | None = None,
    action_predictor: ActionPredictor | None = None,
    *,
    pa_base_width: int = PA_BASE_WIDTH,
    wm_base_width: int = WM_BASE_WIDTH,
    slot_base_width: int = SLOT_BASE_WIDTH,
) -> dict[Tensor, float]:
    """Build parameter-to-multiplier table directly from module parameters.

    Covers ``PatchVAE``, ``PAEncoder``, ``PAPredictor``, ``StatefulMinGRUStack``
    (both ``d_in_pa=384`` and ``no_pa`` ``d_in_pa=32``), ``SpatialSlotMinGRU``,
    ``CausalWindowViT``, and ``ActionPredictor`` (flat or slot-aligned).
    Raises ``ValueError`` if any parameter is missing or if module widths disagree.
    """
    if pa_base_width < 1 or wm_base_width < 1 or slot_base_width < 1:
        raise ValueError("base widths must be >= 1")
    out: dict[Tensor, float] = {}

    if vae is not None:
        _add_vae_mults(out, vae)

    k_enc: float | None = None
    if pa_encoder is not None:
        k_enc = _add_pa_encoder_mults(out, pa_encoder, base_width=pa_base_width)

    if pa_predictor is not None:
        pred_k_enc = pa_predictor.embed.in_features / pa_base_width
        if k_enc is not None and pa_encoder is not None:
            if pa_encoder.width != pa_predictor.embed.in_features:
                raise ValueError(
                    f"PAEncoder width ({pa_encoder.width}) != PAPredictor.embed.in_features "
                    f"({pa_predictor.embed.in_features})"
                )
        else:
            k_enc = pred_k_enc
        _add_pa_predictor_mults(out, pa_predictor, k_enc=k_enc)

    if world_model is not None:
        if isinstance(world_model, StatefulMinGRUStack):
            _add_mingru_mults(out, world_model, base_width=wm_base_width)
        elif isinstance(world_model, SpatialSlotMinGRU):
            _add_spatial_slot_mults(
                out,
                world_model,
                slot_base_width=slot_base_width,
                wm_base_width=wm_base_width,
            )
        elif isinstance(world_model, CausalWindowViT):
            _add_window_vit_mults(out, world_model, base_width=wm_base_width)
        else:
            raise ValueError(
                f"unsupported world_model type {type(world_model).__name__}"
            )

    if action_predictor is not None:
        _add_action_predictor_mults(
            out,
            action_predictor,
            wm_base_width=wm_base_width,
            slot_base_width=slot_base_width,
        )

    for mod in (vae, pa_encoder, pa_predictor, world_model, action_predictor):
        if mod is None:
            continue
        for name, p in mod.named_parameters():
            if p not in out:
                raise ValueError(
                    f"missing muP multiplier for parameter {name!r} of {type(mod).__name__}"
                )

    return out


def _make_base_optimizer(
    kind: str,
    *,
    tau: float,
    tau_m: float,
    tau_v: float,
    eps: float,
    weight_decay: float,
) -> RMSProp | AdamW:
    if kind == "rmsprop":
        return RMSProp(tau=tau, tau_v=tau_v, eps=eps)
    if kind == "adamw":
        return AdamW(
            tau=tau, tau_m=tau_m, tau_v=tau_v, eps=eps, weight_decay=weight_decay
        )
    raise ValueError(f"optimizer kind must be one of {OPTIMIZER_KINDS}, got {kind!r}")


@overload
def _stage_mults(
    mod: nn.Module, all_mults: Mapping[Tensor, float] | None
) -> dict[Tensor, float]: ...


@overload
def _stage_mults(mod: None, all_mults: Mapping[Tensor, float] | None) -> None: ...


def _stage_mults(
    mod: nn.Module | None, all_mults: Mapping[Tensor, float] | None
) -> dict[Tensor, float] | None:
    if mod is None:
        return None
    if all_mults is None:
        return {p: 1.0 for p in mod.parameters()}
    return {p: all_mults[p] for p in mod.parameters()}


def _wrap_stage_optimizer(
    mod: nn.Module,
    *,
    kind: str,
    tau: float,
    tau_m: float,
    tau_v: float,
    eps: float,
    weight_decay: float,
    time_scale: float,
    all_mults: Mapping[Tensor, float] | None,
) -> Optimizer:
    base = _make_base_optimizer(
        kind, tau=tau, tau_m=tau_m, tau_v=tau_v, eps=eps, weight_decay=weight_decay
    )
    scale = _stage_mults(mod, all_mults)
    return TimeScaled(ScaledLR(inner=base, scale=scale), scale=time_scale)


def make_optimizers(
    *,
    vae: PatchVAE,
    pa_encoder: PAEncoder | None = None,
    pa_predictor: PAPredictor | None = None,
    world_model: WorldModel,
    action_predictor: ActionPredictor,
    kind: Literal["rmsprop", "adamw"] | str = "rmsprop",
    tau: float = DEFAULT_TAU,
    vae_tau: float | None = None,
    pa_tau: float | None = None,
    wm_tau: float | None = None,
    tau_m: float = DEFAULT_TAU_M,
    tau_v: float = DEFAULT_TAU_V,
    eps: float = DEFAULT_EPS,
    weight_decay: float = 0.0,
    time_scale: float = 1.0,
    param: str = "mup",
) -> dict[str, Optimizer]:
    """Build per-node time-constant optimizers wrapped in ``ScaledLR`` and ``TimeScaled``.

    Returns a mapping keyed by ``"vae"``, ``"wm"``, ``"act_pred"`` (and
    ``"pa_enc"``, ``"pa_pred"`` when PA is enabled).
    """
    if kind not in OPTIMIZER_KINDS:
        raise ValueError(f"kind must be one of {OPTIMIZER_KINDS}, got {kind!r}")
    if param not in PARAM_MODES:
        raise ValueError(f"param must be one of {PARAM_MODES}, got {param!r}")
    if (pa_encoder is None) != (pa_predictor is None):
        raise ValueError(
            "pa_encoder and pa_predictor must both be provided or both None"
        )
    if not (0.0 < time_scale < math.inf):
        raise ValueError(f"time_scale must be finite and > 0, got {time_scale!r}")

    all_mults = (
        mup_mults(
            vae=vae,
            pa_encoder=pa_encoder,
            pa_predictor=pa_predictor,
            world_model=world_model,
            action_predictor=action_predictor,
        )
        if param == "mup"
        else None
    )

    t_vae = tau if vae_tau is None else vae_tau
    t_pa = tau if pa_tau is None else pa_tau
    t_wm = tau if wm_tau is None else wm_tau

    opts: dict[str, Optimizer] = {
        "vae": _wrap_stage_optimizer(
            vae,
            kind=kind,
            tau=t_vae,
            tau_m=tau_m,
            tau_v=tau_v,
            eps=eps,
            weight_decay=weight_decay,
            time_scale=time_scale,
            all_mults=all_mults,
        ),
        "wm": _wrap_stage_optimizer(
            world_model,
            kind=kind,
            tau=t_wm,
            tau_m=tau_m,
            tau_v=tau_v,
            eps=eps,
            weight_decay=weight_decay,
            time_scale=time_scale,
            all_mults=all_mults,
        ),
        "act_pred": _wrap_stage_optimizer(
            action_predictor,
            kind=kind,
            tau=t_wm,
            tau_m=tau_m,
            tau_v=tau_v,
            eps=eps,
            weight_decay=weight_decay,
            time_scale=time_scale,
            all_mults=all_mults,
        ),
    }
    if pa_encoder is not None and pa_predictor is not None:
        opts["pa_enc"] = _wrap_stage_optimizer(
            pa_encoder,
            kind=kind,
            tau=t_pa,
            tau_m=tau_m,
            tau_v=tau_v,
            eps=eps,
            weight_decay=weight_decay,
            time_scale=time_scale,
            all_mults=all_mults,
        )
        opts["pa_pred"] = _wrap_stage_optimizer(
            pa_predictor,
            kind=kind,
            tau=t_pa,
            tau_m=tau_m,
            tau_v=tau_v,
            eps=eps,
            weight_decay=weight_decay,
            time_scale=time_scale,
            all_mults=all_mults,
        )
    return opts
