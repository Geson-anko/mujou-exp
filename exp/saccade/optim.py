r"""Time-constant optimizers (RMSProp / AdamW + ScaledLR + TimeScaled + Warmup),
step-based cosine AdamW (``StepAdamW`` + ``ScaledStepOptimizer``), and muP
learning-rate multipliers for ``exp/saccade``.

Uses ``mujou.pc.optim`` and ``exp.lib.optim`` exclusively — never imports
``torch.optim`` (which would import ``torch._dynamo`` and re-enable the GIL
under Python 3.14t).
"""

import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, overload, override

import torch
from mujou.pc.optim import AdamW, BoundOptimizer, Optimizer, RMSProp, TimeScaled
from torch import Tensor, nn

from exp.lib.optim import ScaledLR, StepAdamW, Warmup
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
    "PRETRAIN_OPTIMIZER_KINDS",
    "ScaledStepOptimizer",
    "make_optimizers",
    "make_pretrain_optimizers",
    "mup_mults",
]

DEFAULT_TAU = 1e5
DEFAULT_TAU_M = 80.0
DEFAULT_TAU_V = 300.0
DEFAULT_EPS = 1e-8
OPTIMIZER_KINDS = ("rmsprop", "adamw")
PRETRAIN_OPTIMIZER_KINDS = ("adamw", "rmsprop", "step_adamw_cosine")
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


class _BoundGroups(BoundOptimizer):
    """Step each parameter group with its own bound optimizer.

    When ``clip > 0``, clips the global L2 norm across all parameters before
    delegating to per-group optimizers (which should be constructed with
    ``clip=0.0``) so clipping stays invariant to the muP multiplier partition.
    """

    def __init__(
        self,
        count: int,
        groups: list[tuple[list[int], BoundOptimizer]],
        *,
        clip: float = 0.0,
    ) -> None:
        self._count = count
        self._groups = groups
        self._clip = clip

    @override
    def step_(self, grads: Sequence[Tensor], elapsed: float) -> None:
        if len(grads) != self._count:
            raise ValueError(f"{len(grads)} gradients for {self._count} params")
        step_grads: Sequence[Tensor] = grads
        if self._clip > 0.0 and grads:
            with torch.no_grad():
                norm = torch.linalg.vector_norm(
                    torch.stack([torch.linalg.vector_norm(g) for g in grads])
                )
                coef = (self._clip / (norm + 1e-6)).clamp(max=1.0)
                step_grads = [g * coef.to(g) for g in grads]
        for idx, bound in self._groups:
            bound.step_([step_grads[i] for i in idx], elapsed)

    @override
    def state_dict(self) -> dict[str, Any]:
        return {"groups": [bound.state_dict() for _, bound in self._groups]}

    @override
    def load_state_dict(self, state: Mapping[str, Any], /) -> None:
        for (_, bound), saved in zip(self._groups, state["groups"], strict=True):
            bound.load_state_dict(saved)


@dataclass(frozen=True)
class ScaledStepOptimizer(Optimizer):
    """``StepAdamW`` with each parameter's ``lr`` scaled by its ``scale`` multiplier.

    Mirrors ``exp.lib.optim.ScaledLR`` for step-based ``StepAdamW`` (which carries
    ``lr`` rather than ``tau``): parameters sharing a multiplier ``s`` are grouped
    in appearance order and bound to ``dataclasses.replace(inner, lr=inner.lr * s)``.
    Because ``StepAdamW`` applies decoupled weight decay as ``1 - lr * weight_decay``,
    scaling ``lr`` by ``s`` scales both the Adam update and weight decay by ``s``.
    Binding an empty parameter list yields ``_BoundGroups(0, [])``, whose
    ``step_``, ``state_dict``, and ``load_state_dict`` are valid no-ops.

    Raises:
        ValueError: ``inner`` is not a ``StepAdamW``, any multiplier in ``scale``
            is not finite and ``> 0``, or ``bind`` receives a parameter missing
            from ``scale``.
    """

    inner: StepAdamW
    scale: Mapping[Tensor, float] = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.inner, StepAdamW):
            raise ValueError(
                f"ScaledStepOptimizer.inner must be StepAdamW, got {type(self.inner).__name__}"
            )
        if not all(0.0 < s < math.inf for s in self.scale.values()):
            raise ValueError("ScaledStepOptimizer: every scale must be finite and > 0")

    @override
    def bind(self, params: Iterable[Tensor]) -> BoundOptimizer:
        params_list = list(params)
        missing = [tuple(p.shape) for p in params_list if p not in self.scale]
        if missing:
            raise ValueError(f"no scale for the parameters of shapes {missing}")
        groups: dict[float, list[int]] = {}
        for i, p in enumerate(params_list):
            groups.setdefault(self.scale[p], []).append(i)
        if list(groups) == [1.0]:
            return self.inner.bind(params_list)
        global_clip = self.inner.clip
        base_inner = (
            dataclasses.replace(self.inner, clip=0.0)
            if global_clip > 0.0
            else self.inner
        )
        bound: list[tuple[list[int], BoundOptimizer]] = []
        for s, idx in groups.items():
            inner = (
                dataclasses.replace(base_inner, lr=base_inner.lr * s)
                if s != 1.0
                else base_inner
            )
            bound.append((idx, inner.bind([params_list[i] for i in idx])))
        return _BoundGroups(len(params_list), bound, clip=global_clip)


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
    warmup_s: float = 0.0,
    all_mults: Mapping[Tensor, float] | None,
) -> Optimizer:
    base = _make_base_optimizer(
        kind, tau=tau, tau_m=tau_m, tau_v=tau_v, eps=eps, weight_decay=weight_decay
    )
    scale = _stage_mults(mod, all_mults)
    # Nesting invariant: ScaledLR innermost (requires inner.tau), optional Warmup
    # inside TimeScaled so TimeScaled multiplies dt_step by time_scale and Warmup
    # counts logical stream seconds.
    opt: Optimizer = ScaledLR(inner=base, scale=scale)
    if warmup_s > 0.0:
        opt = Warmup(inner=opt, seconds=warmup_s)
    return TimeScaled(opt, scale=time_scale)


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
    vae_warmup_s: float = 0.0,
    pa_warmup_s: float = 0.0,
) -> dict[str, Optimizer]:
    """Build per-node time-constant optimizers wrapped in ``ScaledLR``, optional
    ``Warmup``, and outer ``TimeScaled``.

    Returns a mapping keyed by ``"vae"``, ``"wm"``, ``"act_pred"`` (and
    ``"pa_enc"``, ``"pa_pred"`` when PA is enabled). When ``vae_warmup_s > 0`` or
    ``pa_warmup_s > 0``, ``TimeScaled`` wraps ``Warmup(ScaledLR(...))`` so
    ``TimeScaled`` scales ``elapsed`` by ``time_scale`` and ``Warmup.seconds`` is
    measured in logical stream seconds.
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
    for name, val in (("vae_warmup_s", vae_warmup_s), ("pa_warmup_s", pa_warmup_s)):
        if not (0.0 <= val < math.inf):
            raise ValueError(f"{name} must be finite and >= 0, got {val!r}")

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
            warmup_s=vae_warmup_s,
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
            warmup_s=pa_warmup_s,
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
            warmup_s=pa_warmup_s,
            all_mults=all_mults,
        )
    return opts


def make_pretrain_optimizers(
    *,
    vae: PatchVAE,
    pa_encoder: PAEncoder,
    pa_predictor: PAPredictor,
    pretrain_optim: Literal["adamw", "rmsprop", "step_adamw_cosine"] | str = "adamw",
    tau: float = DEFAULT_TAU,
    vae_tau: float | None = None,
    pa_tau: float | None = None,
    tau_m: float = DEFAULT_TAU_M,
    tau_v: float = DEFAULT_TAU_V,
    eps: float = DEFAULT_EPS,
    weight_decay: float = 0.0,
    time_scale: float = 1.0,
    vae_warmup_s: float = 0.0,
    pa_warmup_s: float = 0.0,
    param: str = "mup",
    step_dt: float = 0.1,
    lr: float | None = None,
    vae_lr: float | None = None,
    pa_lr: float | None = None,
    betas: tuple[float, float] = (0.9, 0.999),
    decay_steps: int = 0,
    min_lr: float = 0.0,
    clip: float = 0.0,
    vae_warmup_steps: int | None = None,
    pa_warmup_steps: int | None = None,
) -> dict[str, Optimizer]:
    """Build ``VAE + PA`` pretraining optimizers keyed by ``"vae"``, ``"pa_enc"``, ``"pa_pred"``.

    Supports three ``pretrain_optim`` regimes:

    - ``"adamw"``: ``mujou.pc.optim.AdamW`` wrapped in ``ScaledLR``
      (-> ``Warmup`` when ``vae_warmup_s > 0`` or ``pa_warmup_s > 0``) -> ``TimeScaled``.
    - ``"rmsprop"``: ``mujou.pc.optim.RMSProp`` wrapped in ``ScaledLR``
      (-> ``Warmup`` when ``vae_warmup_s > 0`` or ``pa_warmup_s > 0``) -> ``TimeScaled``.
    - ``"step_adamw_cosine"``: ``exp.lib.optim.StepAdamW(decay="cosine", ...)`` wrapped
      in ``ScaledStepOptimizer`` when ``param="mup"`` (or ``"sp"``, which binds directly).
      For ``step_adamw_cosine``:
      - Stage LR defaults to ``(step_dt * time_scale) / stage_tau`` unless ``lr``
        (or stage-specific ``vae_lr`` / ``pa_lr``) is provided.
      - Warmup steps use explicit ``vae_warmup_steps`` / ``pa_warmup_steps`` if passed,
        otherwise ``round(warmup_s / (step_dt * time_scale))`` when ``warmup_s > 0``
        (else ``0``), matching ``TimeScaled(Warmup(..., seconds=warmup_s), scale=time_scale)``.
      - ``decay_steps`` must be strictly greater than ``warmup_steps`` (``StepAdamW``
        cosine schedule requirement).

    All wrappers bind cleanly to empty parameter lists (``bind([])``) for frozen
    modules and support ``state_dict`` / ``load_state_dict`` round-trips.
    """
    if pretrain_optim not in PRETRAIN_OPTIMIZER_KINDS:
        raise ValueError(
            f"pretrain_optim must be one of {PRETRAIN_OPTIMIZER_KINDS}, got {pretrain_optim!r}"
        )
    if param not in PARAM_MODES:
        raise ValueError(f"param must be one of {PARAM_MODES}, got {param!r}")
    if not (0.0 < time_scale < math.inf):
        raise ValueError(f"time_scale must be finite and > 0, got {time_scale!r}")
    for name, val in (("vae_warmup_s", vae_warmup_s), ("pa_warmup_s", pa_warmup_s)):
        if not (0.0 <= val < math.inf):
            raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    if not (0.0 < step_dt < math.inf):
        raise ValueError(f"step_dt must be finite and > 0, got {step_dt!r}")
    if decay_steps < 0:
        raise ValueError(f"decay_steps must be >= 0, got {decay_steps!r}")
    if not (0.0 <= min_lr < math.inf):
        raise ValueError(f"min_lr must be finite and >= 0, got {min_lr!r}")
    if not (0.0 <= clip < math.inf):
        raise ValueError(f"clip must be finite and >= 0, got {clip!r}")
    for name, w_steps in (
        ("vae_warmup_steps", vae_warmup_steps),
        ("pa_warmup_steps", pa_warmup_steps),
    ):
        if w_steps is not None and w_steps < 0:
            raise ValueError(f"{name} must be >= 0, got {w_steps!r}")
    for name, lr_val in (("lr", lr), ("vae_lr", vae_lr), ("pa_lr", pa_lr)):
        if lr_val is not None and not (0.0 < lr_val < math.inf):
            raise ValueError(f"{name} must be finite and > 0, got {lr_val!r}")

    all_mults = (
        mup_mults(vae=vae, pa_encoder=pa_encoder, pa_predictor=pa_predictor)
        if param == "mup"
        else None
    )
    t_vae = tau if vae_tau is None else vae_tau
    t_pa = tau if pa_tau is None else pa_tau

    if pretrain_optim in OPTIMIZER_KINDS:
        return {
            "vae": _wrap_stage_optimizer(
                vae,
                kind=pretrain_optim,
                tau=t_vae,
                tau_m=tau_m,
                tau_v=tau_v,
                eps=eps,
                weight_decay=weight_decay,
                time_scale=time_scale,
                warmup_s=vae_warmup_s,
                all_mults=all_mults,
            ),
            "pa_enc": _wrap_stage_optimizer(
                pa_encoder,
                kind=pretrain_optim,
                tau=t_pa,
                tau_m=tau_m,
                tau_v=tau_v,
                eps=eps,
                weight_decay=weight_decay,
                time_scale=time_scale,
                warmup_s=pa_warmup_s,
                all_mults=all_mults,
            ),
            "pa_pred": _wrap_stage_optimizer(
                pa_predictor,
                kind=pretrain_optim,
                tau=t_pa,
                tau_m=tau_m,
                tau_v=tau_v,
                eps=eps,
                weight_decay=weight_decay,
                time_scale=time_scale,
                warmup_s=pa_warmup_s,
                all_mults=all_mults,
            ),
        }

    def _resolve_lr(stage_lr: float | None, stage_tau: float, stage_name: str) -> float:
        if stage_lr is not None:
            return stage_lr
        if lr is not None:
            return lr
        if not (0.0 < stage_tau < math.inf):
            raise ValueError(
                f"{stage_name}_tau must be finite and > 0, got {stage_tau!r}"
            )
        return (step_dt * time_scale) / stage_tau

    def _resolve_warmup_steps(warmup_steps: int | None, warmup_s: float) -> int:
        if warmup_steps is not None:
            return warmup_steps
        return round(warmup_s / (step_dt * time_scale)) if warmup_s > 0.0 else 0

    lr_vae = _resolve_lr(vae_lr, t_vae, "vae")
    lr_pa = _resolve_lr(pa_lr, t_pa, "pa")
    w_vae = _resolve_warmup_steps(vae_warmup_steps, vae_warmup_s)
    w_pa = _resolve_warmup_steps(pa_warmup_steps, pa_warmup_s)

    def _wrap_step(mod: nn.Module, stage_lr: float, warmup_steps: int) -> Optimizer:
        if decay_steps <= warmup_steps:
            raise ValueError(
                f"step_adamw_cosine requires decay_steps ({decay_steps}) > "
                f"warmup_steps ({warmup_steps})"
            )
        base = StepAdamW(
            lr=stage_lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            warmup_steps=warmup_steps,
            decay="cosine",
            decay_steps=decay_steps,
            min_lr=min_lr,
            clip=clip,
        )
        return ScaledStepOptimizer(inner=base, scale=_stage_mults(mod, all_mults))

    return {
        "vae": _wrap_step(vae, lr_vae, w_vae),
        "pa_enc": _wrap_step(pa_encoder, lr_pa, w_pa),
        "pa_pred": _wrap_step(pa_predictor, lr_pa, w_pa),
    }
