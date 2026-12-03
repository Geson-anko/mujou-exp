r"""P3: Joint VAE -> PA learned by PC-ALM (``plans/vae-pa.md`` 4, 5 and
``plans/vae-pa-v2.md``).

Topology (3 learning nodes + input, strictly local and asynchronous):

    inp (PAInput) -> vae (VAENode) -> pa_enc (PAEncoderNode) <-> pa_pred (PAPredictorNode)

- ``VAENode``: one node enclosing the tubelet VAE and its $\beta$-ELBO
  (``--beta``, default 1.0). It computes its own local $\beta$-ELBO gradient
  (``-ELBO_beta / D``) and sends detached merged tokens $\mu$ ``(B, 256, 32)``
  forward on a unidirectional port. No credit returns from PA to the VAE —
  "no gradient into the VAE" is enforced by the node boundary itself.
  ``stats`` is emitted on learning updates only (when the decoder runs).
- ``PAEncoderNode``: owns ``encoder: TokenEncoder | PAEncoder`` only (no
  reference to ``Predictor``), supporting ``--norm`` (``pre``, ``peri``,
  ``hybrid``, ``pre-qk``), ``--enc-width``, and ``--enc-blocks``. Passes only
  the visible tokens through the ViT blocks, scatters them back into
  fixed-shape ``(B, 256, enc_width)`` with exact zeros at hidden positions,
  and holds PC-ALM state $(r, \lambda)$ of shape ``(B, 256, enc_width)``.
  Relaxes $(r, \lambda)$ with credit $g$ from ``PAPredictorNode`` via
  ``pc.functional.relax_`` and differentiates its local energy
  $E = -\langle h_{\mathrm{ctx}}, \delta \rangle$ solely with respect to its
  own encoder parameters when its ``LearnClock`` fires. As in
  ``mujou.pc.Layer``, it relays the target ``y`` (VAE $\mu$ tokens) and
  ``hidden`` mask in ``PAActivity`` so ``PAPredictorNode`` always pairs each
  ``h_ctx`` with the target of the exact same write without hop skew.
- ``PAPredictorNode``: owns ``predictor: Predictor | LinearKoopmanPredictor``
  only. Pairs ``h_ctx`` with the carried target ``y`` and ``hidden`` mask
  (covering all ``pa.ARMS``, including v2 generalized masks ``G``/``Gs``),
  runs the predictor, and differentiates the masked L2 loss locally with
  respect to detached ``h_ctx`` (sending exact credit $g_{\mathrm{in}}$ back
  to ``PAEncoderNode``) and its own predictor parameters.

Under ``mujou.run_manually`` with default ``TimeConstants``
(``tau.h=4e-3, tau.lam=2e-3, tau.r=4e-3``, ``period=2e-3``), 3 hops
(``inp -> vae -> pa_enc -> pa_pred``) deliver exact BP credit to ``pa_enc``
by step 5 (``learn_interval = 5 * period = 10 ms``), where all three nodes
learn simultaneously from the pre-update weights. Checkpoints match
``exp.vision.pa``'s format and load directly into ``pa.h_fn`` / ``pa.vae_fn``
and ``pa.h_halves`` / ``pa.vae_halves``.
"""

import argparse
import importlib
import json
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypedDict, override

import mujou.pc as pc
import torch
import yaml
from mujou.pc.msg import rows
from mujou.pc.optim import BoundOptimizer, Optimizer
from mujou.time import Timestamp
from mujou.types import Device
from torch import Tensor

import mujou
from exp.lib import ckpt
from exp.lib.elbo import LEVELS, gauss_kl, gauss_nll
from exp.lib.png import write_png
from exp.lib.provenance import of_diagnosis
from exp.lib.tours.stacks import tours_root
from exp.vision import fnd_jepa, pa, tok_vae
from exp.vision.compose import from_dict, to_dict
from exp.vision.fnd_jepa import attend, context_index
from exp.vision.hi128 import hires_conf
from exp.vision.iid import DRAW_SEED, NOISE_SEED, Units, draw_lags, lr_at
from exp.vision.jepa import (
    PRED_BLOCKS,
    PRED_WIDTH,
    JEPAModules,
    Predictor,
    TokenEncoder,
    sincos_3d,
    take,
)
from exp.vision.jepa_iid import MASK_SEED, ckpt_steps, v16_config
from exp.vision.models import Block
from exp.vision.pa import NORMS, S_MAX, SPACING_SEED, LinearKoopmanPredictor, PAEncoder
from exp.vision.schema.model import HEAD_DIM
from exp.vision.schema.run import RunConf
from exp.vision.tok_vae import SHAPES, TUBELET, Shape, TubeletVAE
from mujou import DictSpec, MultiPort, Node, Port, TensorSpec, TimestampSpec

__all__ = [
    "ARMS",
    "HOPS",
    "STEPS_PER_BATCH",
    "CosineAdamW",
    "PAEncoderNode",
    "PAInput",
    "PAPredictorNode",
    "VAENode",
    "VAEPAPC",
    "default_tau",
    "make_optimizers",
    "main",
    "train",
]

ARMS = pa.ARMS  # all arms supported by pa.py
HOPS = 3  # inp -> vae -> pa_enc -> pa_pred
STEPS_PER_BATCH = 5  # steps 1..4 deliver exact credit; step 5 relaxes and learns
_SCALAR = TensorSpec(())


def default_tau() -> pc.TimeConstants:
    """Default PC-ALM time constants (``period = 2 ms``, exact 1-step relaxation)."""
    return pc.TimeConstants(h=4e-3, lam=2e-3, r=4e-3)


def _count(valid: Tensor, like: Tensor) -> tuple[Tensor, Tensor]:
    n = valid.to(like.dtype).sum()
    return n, len(valid) / n.clamp(min=1)


def _encode_tokens(
    encoder: TokenEncoder | PAEncoder,
    tokens: Tensor,
    heads: int,
    keep: Tensor | None = None,
    valid: Tensor | None = None,
    *,
    times: int = 4,
    causal: bool = False,
    final_ln: bool = True,
    again: bool = False,
    hidden: Tensor | None = None,
) -> Tensor:
    """Run ``encoder``'s ViT blocks on tokens (delegates to
    ``pa.encode_encoder``)."""
    return pa.encode_encoder(
        encoder,
        tokens,
        heads,
        keep,
        valid,
        times=times,
        causal=causal,
        final_ln=final_ln,
        again=again,
        hidden=hidden,
    )


# -- message specs --------------------------------------------------------------


class PAInputSample(TypedDict):
    x: Tensor
    u: Tensor
    eps: Tensor
    hidden: Tensor
    ell: Tensor
    mask: Tensor
    reset: Tensor


class PAInputSampleG2(TypedDict):
    x: Tensor
    x_target: Tensor
    u: Tensor
    eps: Tensor
    hidden: Tensor
    pred_mask: Tensor
    ell: Tensor
    mask: Tensor
    reset: Tensor


class PAInputActivity(TypedDict):
    x: Tensor
    u: Tensor
    eps: Tensor
    hidden: Tensor
    ell: Tensor
    mask: Tensor
    reset: Tensor
    time: Timestamp


class PAInputActivityG2(TypedDict):
    x: Tensor
    x_target: Tensor
    u: Tensor
    eps: Tensor
    hidden: Tensor
    pred_mask: Tensor
    ell: Tensor
    mask: Tensor
    reset: Tensor
    time: Timestamp


class VAETokens(TypedDict):
    tokens: Tensor
    hidden: Tensor
    ell: Tensor
    mask: Tensor
    reset: Tensor
    time: Timestamp


class VAETokensG2(TypedDict):
    tokens: Tensor
    tokens_target: Tensor
    hidden: Tensor
    pred_mask: Tensor
    ell: Tensor
    mask: Tensor
    reset: Tensor
    time: Timestamp


class PAActivity(TypedDict):
    h: Tensor
    y: Tensor
    hidden: Tensor
    ell: Tensor
    mask: Tensor
    reset: Tensor
    time: Timestamp


class PAActivityG2(TypedDict):
    h: Tensor
    y: Tensor
    hidden: Tensor
    pred_mask: Tensor
    ell: Tensor
    mask: Tensor
    reset: Tensor
    time: Timestamp


class VAEStats(TypedDict):
    elbo: Tensor
    nll: Tensor
    kl: Tensor
    sq: Tensor
    log_sigma: Tensor
    time: Timestamp


class PAStats(TypedDict):
    loss: Tensor
    time: Timestamp


VAE_STATS = DictSpec(
    VAEStats,
    elbo=_SCALAR,
    nll=_SCALAR,
    kl=_SCALAR,
    sq=_SCALAR,
    log_sigma=_SCALAR,
    time=TimestampSpec(),
)
PA_STATS = DictSpec(PAStats, loss=_SCALAR, time=TimestampSpec())


# -- step-indexed AdamW matching pa.py's iid.lr_at + muP ------------------------


@dataclass(frozen=True, kw_only=True)
class CosineAdamW(Optimizer):
    """Per-node AdamW (no weight decay) matching ``pa.py``'s ``iid.lr_at``
    schedule and per-parameter muP multipliers exactly on every step
    ``0..steps - 1``."""

    lr: float
    warmup: int
    steps: int
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    scale: Mapping[Tensor, float] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not 0 < self.lr < math.inf:
            raise ValueError(f"CosineAdamW.lr must be finite and > 0, got {self.lr!r}")
        if self.warmup < 1 or self.steps < 1:
            raise ValueError("CosineAdamW requires warmup >= 1 and steps >= 1")
        if len(self.betas) != 2 or not all(0 <= b < 1 for b in self.betas):
            raise ValueError(f"betas must be two in [0, 1), got {self.betas!r}")
        if not 0 < self.eps < math.inf:
            raise ValueError(f"eps must be finite and > 0, got {self.eps!r}")
        if not all(0 < s < math.inf for s in self.scale.values()):
            raise ValueError("CosineAdamW: every scale must be finite and > 0")

    @override
    def bind(self, params: Iterable[Tensor]) -> BoundOptimizer:
        ps = list(params)
        mults = [self.scale.get(p, 1.0) for p in ps]
        return _BoundCosineAdamW(ps, mults, self)


class _BoundCosineAdamW(BoundOptimizer):
    def __init__(
        self, params: list[Tensor], mults: list[float], config: CosineAdamW
    ) -> None:
        self._params = params
        self._mults = mults
        self._config = config
        self._m = [torch.zeros_like(p) for p in params]
        self._v = [torch.zeros_like(p) for p in params]
        self._step = torch.zeros((), dtype=torch.int64)

    @override
    def step_(self, grads: Sequence[Tensor], elapsed: float) -> None:
        if len(grads) != len(self._params):
            raise ValueError(f"{len(grads)} gradients for {len(self._params)} params")
        if elapsed == 0:
            return
        c = self._config
        step = int(self._step)  # 0-indexed, matching pa.py's iid.lr_at(step, ...)
        t = step + 1
        self._step.fill_(t)
        rate = lr_at(step, lr=c.lr, warmup=c.warmup, steps=c.steps)
        b1, b2 = c.betas
        c1, c2 = 1.0 - b1**t, 1.0 - b2**t
        sqrt_c2 = math.sqrt(c2)
        with torch.no_grad():
            for p, g, m, v, mult in zip(
                self._params, grads, self._m, self._v, self._mults, strict=True
            ):
                m.lerp_(g, 1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                denom = (v.sqrt() / sqrt_c2).add_(c.eps)
                p.addcdiv_(m, denom, value=-(rate * mult) / c1)

    @override
    def state_dict(self) -> dict[str, Any]:
        return {"m": list(self._m), "v": list(self._v), "step": self._step}

    @override
    def load_state_dict(self, state: Mapping[str, Any], /) -> None:
        with torch.no_grad():
            for mine, saved in zip(self._m, state["m"], strict=True):
                mine.copy_(saved)
            for mine, saved in zip(self._v, state["v"], strict=True):
                mine.copy_(saved)
        self._step.copy_(state["step"])


# -- nodes ----------------------------------------------------------------------


class PAInput(Node):
    """Input node that forwards host-written 128 px stacks, noise and masks
    with their write timestamp (mirrors ``mujou.pc.Input``)."""

    def __init__(
        self,
        *,
        x: TensorSpec,
        u: TensorSpec,
        eps: TensorSpec,
        hidden: TensorSpec,
        batch: int,
        period: float,
        two_stack: bool = False,
        device: Device = "cpu",
    ) -> None:
        super().__init__(device=device, period=period)
        self._two_stack = two_stack
        mask = TensorSpec((batch,), torch.bool)
        ell = TensorSpec((batch,), torch.float64)
        # Any: covers both single-stack and two-stack (G2) DictSpec variants.
        self.sample_spec: DictSpec[Any]
        self.act_spec: DictSpec[Any]
        if two_stack:
            self.sample_spec = DictSpec(
                PAInputSampleG2,
                x=x,
                x_target=x,
                u=u,
                eps=eps,
                hidden=hidden,
                pred_mask=hidden,
                ell=ell,
                mask=mask,
                reset=mask,
            )
            self.act_spec = DictSpec(
                PAInputActivityG2,
                x=x,
                x_target=x,
                u=u,
                eps=eps,
                hidden=hidden,
                pred_mask=hidden,
                ell=ell,
                mask=mask,
                reset=mask,
                time=TimestampSpec(),
            )
        else:
            self.sample_spec = DictSpec(
                PAInputSample,
                x=x,
                u=u,
                eps=eps,
                hidden=hidden,
                ell=ell,
                mask=mask,
                reset=mask,
            )
            self.act_spec = DictSpec(
                PAInputActivity,
                x=x,
                u=u,
                eps=eps,
                hidden=hidden,
                ell=ell,
                mask=mask,
                reset=mask,
                time=TimestampSpec(),
            )
        self.prev: Port[Any, Any] = Port(recv=self.sample_spec)
        self.next: Port[Any, Any] = Port(send=self.act_spec)

    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        sample, written_at = self.prev.recv_with_time()
        msg: dict[str, Any] = {
            "x": sample["x"],
            "u": sample["u"],
            "eps": sample["eps"],
            "hidden": sample["hidden"],
            "ell": sample["ell"],
            "mask": sample["mask"],
            "reset": sample["reset"],
            "time": Timestamp(ns=0) if written_at is None else written_at,
        }
        if self._two_stack:
            msg["x_target"] = sample["x_target"]
            msg["pred_mask"] = sample["pred_mask"]
        self.next.send(msg)


def _vae_posterior(vae: TubeletVAE, x: Tensor) -> tuple[Tensor, Tensor]:
    return vae.posterior(x)


def _vae_decode(vae: TubeletVAE, z: Tensor) -> Tensor:
    return vae.decode(z)


def _prepare_compile_runtime(device: torch.device) -> None:
    """Configure single-process Inductor compilation and pre-import Triton on the
    main thread before ``mujou`` spawns background worker threads."""
    import torch._inductor.config as inductor_cfg

    inductor_cfg.compile_threads = 1
    if device.type == "cuda":
        try:
            importlib.import_module("triton")
        except ImportError:
            pass


class VAENode(Node):
    """Level-1 VAE node: learns its own tubelet ELBO locally and sends
    detached merged tokens $\\mu$ (optionally pullback-scaled) ``(B, 256, 32)``
    forward without receiving any credit from PA. When ``in_spec`` includes
    ``x_target`` (arm ``G2``), also computes detached ``tokens_target`` under
    ``torch.no_grad()`` without altering the VAE's local ELBO gradient.
    Emits ``stats`` on learning updates only."""

    def __init__(
        self,
        vae: TubeletVAE,
        *,
        in_spec: DictSpec[Any],
        tau: pc.TimeConstants,
        optimizer: Optimizer,
        learn_interval: float | None,
        pullback: bool = False,
        lookahead: bool = False,
        beta: float = 1.0,
        amp_bf16: bool = False,
        compile_model: bool = False,
        device: Device = "cpu",
    ) -> None:
        super().__init__(device=device, period=tau.period)
        if not (0.0 <= beta < math.inf):
            raise ValueError(f"beta must be finite and >= 0, got {beta!r}")
        self._two_stack = "x_target" in in_spec.specs
        if lookahead and self._two_stack:
            raise ValueError("lookahead and two_stack are mutually exclusive")
        self.vae = vae
        self._pullback = pullback
        self._lookahead = lookahead
        self._beta = beta
        self._amp_bf16 = amp_bf16
        self._posterior_fn: Any = (
            torch.compile(_vae_posterior) if compile_model else _vae_posterior
        )
        self._decode_fn: Any = (
            torch.compile(_vae_decode) if compile_model else _vae_decode
        )
        self.clock = pc.clock.LearnClock.of(
            tau, period=self.period, learn_interval=learn_interval
        )
        self._params = [p for p in vae.parameters() if p.requires_grad]
        self.optimizer = optimizer.bind(self._params)
        x_spec = in_spec.field("x", TensorSpec)
        mask_spec = in_spec.field("mask", TensorSpec)
        hidden_spec = in_spec.field("hidden", TensorSpec)
        ell_spec = in_spec.field("ell", TensorSpec)
        self._b = x_spec.shape[0]
        self._in_frames = x_spec.shape[1] - (TUBELET if lookahead else 0)
        self._d_vals = self._in_frames * math.prod(x_spec.shape[2:])
        dtype = vae.log_sigma.dtype
        n_tok = (x_spec.shape[1] // TUBELET) * tok_vae.PA_GRID * tok_vae.PA_GRID
        tok_spec = TensorSpec((self._b, n_tok, pa.TOKEN_DIM), dtype)
        # Any: covers single-stack VAETokens and two-stack VAETokensG2.
        self.tok_spec: DictSpec[Any]
        if self._two_stack:
            pred_mask_spec = in_spec.field("pred_mask", TensorSpec)
            self.tok_spec = DictSpec(
                VAETokensG2,
                tokens=tok_spec,
                tokens_target=tok_spec,
                hidden=hidden_spec,
                pred_mask=pred_mask_spec,
                ell=ell_spec,
                mask=mask_spec,
                reset=mask_spec,
                time=TimestampSpec(),
            )
        else:
            self.tok_spec = DictSpec(
                VAETokens,
                tokens=tok_spec,
                hidden=hidden_spec,
                ell=ell_spec,
                mask=mask_spec,
                reset=mask_spec,
                time=TimestampSpec(),
            )
        self.prev: Port[Any, Any] = Port(recv=in_spec)
        # Unidirectional: PA cannot return credit to the VAE.
        self.next: Port[Any, Any] = Port(send=self.tok_spec)
        self.stats = Port(send=VAE_STATS)

    def _ctx(self) -> Any:
        return (
            torch.autocast(
                device_type=self.vae.log_sigma.device.type, dtype=torch.bfloat16
            )
            if self._amp_bf16
            else nullcontext()
        )

    def _encode_detached(
        self, mu: Tensor, x_fut: Tensor | None, w: Tensor | None
    ) -> Tensor:
        dt = self.vae.log_sigma.dtype
        toks = tok_vae.merge(mu * w if w is not None else mu)
        if x_fut is None:
            return toks
        with torch.no_grad():
            with self._ctx():
                mu_fut = self._posterior_fn(self.vae, x_fut)[0].detach().to(dt)
            fut_toks = tok_vae.merge(mu_fut * w if w is not None else mu_fut)
        return torch.cat([toks, fut_toks], dim=1)

    @torch.no_grad()
    def _encode_target(self, x_target: Tensor, w: Tensor | None) -> Tensor:
        dt = self.vae.log_sigma.dtype
        with self._ctx():
            mu_t = self._posterior_fn(self.vae, x_target)[0].detach().to(dt)
        return tok_vae.merge(mu_t * w if w is not None else mu_t)

    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        act = self.prev.recv()
        tick = self.clock.tick(dt, act["time"], self.timer.now())
        valid = act["mask"]
        learn = tick.learn and bool(valid.any())
        x_raw = act["x"]
        x_in = x_raw[:, : self._in_frames] if self._lookahead else x_raw
        x_fut = x_raw[:, self._in_frames :] if self._lookahead else None
        if not learn:
            with torch.no_grad():
                with self._ctx():
                    mu = self._posterior_fn(self.vae, x_in)[0].to(
                        self.vae.log_sigma.dtype
                    )
                w = pa.pullback_scale(self.vae) if self._pullback else None
                tokens = self._encode_detached(mu, x_fut, w)
                tokens_target = (
                    self._encode_target(act["x_target"], w) if self._two_stack else None
                )
            msg: dict[str, Any] = {
                "tokens": tokens,
                "hidden": act["hidden"],
                "ell": act["ell"],
                "mask": valid,
                "reset": act["reset"],
                "time": act["time"],
            }
            if self._two_stack:
                assert tokens_target is not None
                msg["tokens_target"] = tokens_target
                msg["pred_mask"] = act["pred_mask"]
            self.next.send(msg)
            return
        w = pa.pullback_scale(self.vae) if self._pullback else None
        tokens, elbo, nll, kl, sq, g_theta = self._elbo_grad(
            x_in, x_fut, act["u"], act["eps"], valid, w
        )
        tokens_target = (
            self._encode_target(act["x_target"], w) if self._two_stack else None
        )
        out_msg: dict[str, Any] = {
            "tokens": tokens,
            "hidden": act["hidden"],
            "ell": act["ell"],
            "mask": valid,
            "reset": act["reset"],
            "time": act["time"],
        }
        if self._two_stack:
            assert tokens_target is not None
            out_msg["tokens_target"] = tokens_target
            out_msg["pred_mask"] = act["pred_mask"]
        self.next.send(out_msg)
        self.stats.send(
            {
                "elbo": elbo.float(),
                "nll": nll.float(),
                "kl": kl.float(),
                "sq": sq.float(),
                "log_sigma": self.vae.log_sigma.detach().float(),
                "time": act["time"],
            }
        )
        self.optimizer.step_([g / self._b for g in g_theta], tick.elapsed)

    def _elbo_grad(
        self,
        x: Tensor,
        x_fut: Tensor | None,
        u: Tensor,
        eps: Tensor,
        valid: Tensor,
        w: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, list[Tensor]]:
        dt = self.vae.log_sigma.dtype
        # Mask out invalid rows BEFORE loss computation so NaNs in masked rows
        # never contaminate gradients via 0 * NaN.
        u_clean = torch.where(rows(valid, u), u.to(dt), 0.0)
        eps_clean = torch.where(rows(valid, eps), eps.to(dt), 0.0)
        n, weight = _count(valid, u_clean)
        per_n = n.clamp(min=1)
        with torch.enable_grad():
            with self._ctx():
                mu_raw, logvar_raw = self._posterior_fn(self.vae, x)
            mu, logvar = mu_raw.to(dt), logvar_raw.to(dt)
            z = mu + (0.5 * logvar).exp() * eps_clean
            with self._ctx():
                y_hat = self._decode_fn(self.vae, z).to(dt)
            y = (x.to(dt) + u_clean) / LEVELS
            nll_b = torch.where(valid, gauss_nll(y, y_hat, self.vae.log_sigma), 0.0)
            kl_b = torch.where(valid, gauss_kl(mu, logvar).flatten(1).sum(1), 0.0)
            loss_b = (
                nll_b
                if self._beta == 0.0
                else (nll_b + kl_b if self._beta == 1.0 else nll_b + self._beta * kl_b)
            )
            elbo_b = loss_b / self._d_vals
            energy = weight * elbo_b.sum()
            # Local autograd inside VAENode only (no graph crosses node ports).
            g_theta = list(
                torch.autograd.grad(energy, self._params, materialize_grads=True)
            )
        sq_b = torch.where(valid, (y - y_hat.detach()).square().flatten(1).sum(1), 0.0)
        return (
            self._encode_detached(mu.detach(), x_fut, w),
            elbo_b.detach().sum() / per_n,
            nll_b.detach().sum() / per_n,
            kl_b.detach().sum() / per_n,
            sq_b.sum() / per_n,
            g_theta,
        )


class PAEncoderNode(Node):
    """Level-2 PA encoder node: owns ``encoder`` (``TokenEncoder`` or
    ``PAEncoder``) only, encodes visible tokens (or all tokens causally for
    ``LinearKoopmanPredictor``), and relaxes PC-ALM state $(r, \\lambda)$ using
    credit from ``PAPredictorNode``."""

    def __init__(
        self,
        encoder: TokenEncoder | PAEncoder,
        *,
        heads: int,
        times: int = 4,
        tok_spec: DictSpec[Any],
        tau: pc.TimeConstants,
        optimizer: Optimizer,
        learn_interval: float | None,
        causal: bool = False,
        final_ln: bool = True,
        linear_pred: bool = False,
        lookahead: bool = False,
        checkpoint_blocks: bool = False,
        amp_bf16: bool = False,
        compile_model: bool = False,
        device: Device = "cpu",
    ) -> None:
        super().__init__(device=device, period=tau.period)
        self.encoder = encoder  # nn.Module attribute: automatically in state_dict()
        self._two_stack = "tokens_target" in tok_spec.specs
        self._heads = heads
        self._times = times
        self._causal = causal or (linear_pred and not lookahead)
        self._final_ln = final_ln
        self._linear_pred = linear_pred
        self._lookahead = lookahead
        self._again = checkpoint_blocks
        self._amp_bf16 = amp_bf16
        self._encode_fn: Any = (
            torch.compile(_encode_tokens) if compile_model else _encode_tokens
        )
        self._enc_mask_token = pa.has_enc_mask_token(encoder)
        self._tau = tau
        self.clock = pc.clock.LearnClock.of(
            tau, period=self.period, learn_interval=learn_interval
        )
        self._params = [p for p in encoder.parameters() if p.requires_grad]
        self.optimizer = optimizer.bind(self._params)
        y_spec = tok_spec.field("tokens", TensorSpec)
        hidden_spec = tok_spec.field("hidden", TensorSpec)
        ell_spec = tok_spec.field("ell", TensorSpec)
        mask_spec = tok_spec.field("mask", TensorSpec)
        self._b = y_spec.shape[0]
        self._in_toks = times * tok_vae.PA_GRID * tok_vae.PA_GRID
        with torch.no_grad():
            width = _encode_tokens(
                encoder,
                y_spec.zeros(device=self.device)[:1, : self._in_toks],
                heads,
                times=times,
                causal=self._causal,
                final_ln=final_ln,
            ).shape[-1]
        h_spec = TensorSpec((self._b, self._in_toks, width), y_spec.dtype)
        self.r = h_spec.zeros(device=self.device)
        self.lam = h_spec.zeros(device=self.device)
        # Any: covers single-stack PAActivity and two-stack PAActivityG2.
        self.act_spec: DictSpec[Any]
        if self._two_stack:
            y_target_spec = tok_spec.field("tokens_target", TensorSpec)
            pred_mask_spec = tok_spec.field("pred_mask", TensorSpec)
            self.act_spec = DictSpec(
                PAActivityG2,
                h=h_spec,
                y=y_target_spec,
                hidden=hidden_spec,
                pred_mask=pred_mask_spec,
                ell=ell_spec,
                mask=mask_spec,
                reset=mask_spec,
                time=TimestampSpec(),
            )
        else:
            self.act_spec = DictSpec(
                PAActivity,
                h=h_spec,
                y=y_spec,
                hidden=hidden_spec,
                ell=ell_spec,
                mask=mask_spec,
                reset=mask_spec,
                time=TimestampSpec(),
            )
        # Unidirectional receive from VAENode (no credit sent upstream).
        self.prev: Port[Any, Any] = Port(recv=tok_spec)
        self.next: MultiPort[Any, Tensor] = MultiPort(send=self.act_spec, recv=h_spec)

    def _encode_visible(self, tokens: Tensor, hidden: Tensor) -> Tensor:
        dt = self.r.dtype
        ctx = (
            torch.autocast(device_type=tokens.device.type, dtype=torch.bfloat16)
            if self._amp_bf16
            else nullcontext()
        )
        tok_in = tokens[:, : self._in_toks] if self._lookahead else tokens
        if self._linear_pred:
            with ctx:
                h = self._encode_fn(
                    self.encoder,
                    tok_in,
                    self._heads,
                    times=self._times,
                    causal=self._causal,
                    final_ln=self._final_ln,
                    again=self._again,
                )
            return h.to(dt)
        if self._enc_mask_token:
            with ctx:
                h = self._encode_fn(
                    self.encoder,
                    tokens,
                    self._heads,
                    times=self._times,
                    causal=self._causal,
                    final_ln=self._final_ln,
                    again=self._again,
                    hidden=hidden,
                )
            return torch.where(hidden[..., None], 0.0, h.to(dt))
        keep, ctx_valid, slot = context_index(hidden)
        with ctx:
            ctx_h = self._encode_fn(
                self.encoder,
                tokens,
                self._heads,
                keep,
                ctx_valid,
                times=self._times,
                causal=self._causal,
                final_ln=self._final_ln,
                again=self._again,
            )
        scattered = take(ctx_h.to(dt), slot)
        return torch.where(hidden[..., None], torch.zeros_like(scattered), scattered)

    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        act = self.prev.recv()
        tick = self.clock.tick(dt, act["time"], self.timer.now())
        if tick.new:
            reset = rows(act["reset"], self.r)
            self.r.masked_fill_(reset, 0.0)
            self.lam.masked_fill_(reset, 0.0)
        g = sum(self.next.recv().values(), torch.zeros_like(self.r))
        pc.functional.relax_(self.r, self.lam, g, tick.dt, self._tau)
        valid = act["mask"]
        learn = tick.learn and bool(valid.any())
        if not learn:
            with torch.no_grad():
                h_ctx = self._encode_visible(act["tokens"], act["hidden"])
            g_theta: list[Tensor] = []
        else:
            delta = torch.where(rows(valid, self.r), self.r + self.lam, 0.0)
            with torch.enable_grad():
                h_ctx = self._encode_visible(act["tokens"].detach(), act["hidden"])
                energy = (h_ctx * -delta).sum()
                # Local VJP inside PAEncoderNode only (tokens are detached).
                g_theta = list(
                    torch.autograd.grad(energy, self._params, materialize_grads=True)
                )
            h_ctx = h_ctx.detach()
        out_msg: dict[str, Any] = {
            "h": h_ctx,
            "y": act["tokens_target"] if self._two_stack else act["tokens"],
            "hidden": act["hidden"],
            "ell": act["ell"],
            "mask": valid,
            "reset": act["reset"],
            "time": act["time"],
        }
        if self._two_stack:
            out_msg["pred_mask"] = act["pred_mask"]
        self.next.send(out_msg)
        if learn:
            self.optimizer.step_([g / self._b for g in g_theta], tick.elapsed)


def _predict_transformer_fn(
    pred: Predictor,
    h_ctx: Tensor,
    hidden: Tensor,
    ell: Tensor | None,
    *,
    times: int,
    amp_bf16: bool,
) -> Tensor:
    dt = h_ctx.dtype
    ctx = (
        torch.autocast(device_type=h_ctx.device.type, dtype=torch.bfloat16)
        if amp_bf16
        else nullcontext()
    )
    dim = pred.mask_token.shape[0]
    grid = math.isqrt(hidden.shape[1] // times)
    with ctx:
        if ell is None:
            table = sincos_3d(times, grid, dim).to(h_ctx)
        else:
            table = pred.st_positions(times, ell).to(h_ctx)
        c = pred.embed(h_ctx)
        x = torch.where(hidden[..., None], pred.mask_token.to(c.dtype), c) + table.to(
            c.dtype
        )
        for block in pred.blocks:
            assert isinstance(block, Block)
            x = attend(block, x, dim // HEAD_DIM)
        out = pred.out(pred.norm(x))
    return out.to(dt)


class PAPredictorNode(Node):
    """Level-2 PA predictor output node: owns ``predictor`` (``Predictor`` or
    ``LinearKoopmanPredictor``) only, predicts future/hidden tokens from
    ``PAEncoderNode``'s output, sends credit $g_{\\mathrm{in}}$ back to
    ``PAEncoderNode``, and updates its own predictor parameters."""

    def __init__(
        self,
        predictor: Predictor | LinearKoopmanPredictor,
        *,
        times: int,
        act_spec: DictSpec[Any],
        tau: pc.TimeConstants,
        optimizer: Optimizer,
        learn_interval: float | None,
        scaled: bool = False,
        vis_weight: float = 0.0,
        lookahead: bool = False,
        amp_bf16: bool = False,
        compile_model: bool = False,
        device: Device = "cpu",
    ) -> None:
        super().__init__(device=device, period=tau.period)
        self.predictor = predictor  # nn.Module attribute: automatically in state_dict()
        self._two_stack = "pred_mask" in act_spec.specs
        if isinstance(predictor, LinearKoopmanPredictor) and self._two_stack:
            raise ValueError(
                "LinearKoopmanPredictor and two_stack are mutually exclusive"
            )
        self._times = times
        self._scaled = scaled
        self._vis_weight = vis_weight
        self._lookahead = lookahead
        self._amp_bf16 = amp_bf16
        self._pred_fn: Any = (
            torch.compile(_predict_transformer_fn)
            if compile_model
            else _predict_transformer_fn
        )
        self.clock = pc.clock.LearnClock.of(
            tau, period=self.period, learn_interval=learn_interval
        )
        self._params = [p for p in predictor.parameters() if p.requires_grad]
        self.optimizer = optimizer.bind(self._params)
        h_spec = act_spec.field("h", TensorSpec)
        self._b = h_spec.shape[0]
        self.prev: Port[Tensor, Any] = Port(send=h_spec, recv=act_spec)
        self.stats = Port(send=PA_STATS)

    def _predict_transformer(
        self, pred: Predictor, h_ctx: Tensor, hidden: Tensor, ell: Tensor | None
    ) -> Tensor:
        return self._pred_fn(
            pred,
            h_ctx,
            hidden,
            ell,
            times=self._times,
            amp_bf16=self._amp_bf16,
        )

    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        act = self.prev.recv()
        tick = self.clock.tick(dt, act["time"], self.timer.now())
        valid = act["mask"]
        learn = tick.learn and bool(valid.any())
        n, weight = _count(valid, act["h"])
        params = self._params if learn else []
        pred = self.predictor
        with torch.enable_grad():
            leaf = act["h"].detach().requires_grad_()
            hidden = act["hidden"]
            ell = torch.where(valid, act["ell"], 0.0) if self._scaled else None
            if isinstance(pred, LinearKoopmanPredictor):
                target = torch.where(rows(valid, act["y"]), act["y"].detach(), 0.0)
                k_ctx = (
                    torch.autocast(device_type=leaf.device.type, dtype=torch.bfloat16)
                    if self._amp_bf16
                    else nullcontext()
                )
                b, total, _ = leaf.shape
                per_t = total // self._times
                h4 = leaf.reshape(b, self._times, per_t, -1)
                if self._lookahead:
                    y_in4 = target[:, :total].reshape(b, self._times, per_t, -1)
                    y_fut = target[:, total:]  # (B, P, 32)
                    h_last = h4[:, -1]
                    tau_b = (
                        torch.zeros(b, device=leaf.device, dtype=torch.float64)
                        if ell is None
                        else ell.double()
                    )
                    with k_ctx:
                        y_hat = pred.predict(h_last, tau_b).to(target.dtype)
                    per = (y_hat - y_fut).square().mean((-2, -1))
                    if self._vis_weight > 0.0:
                        with k_ctx:
                            vis_hat = pred.reconstruct(h_last).to(target.dtype)
                        vis_err = (vis_hat - y_in4[:, -1]).square().mean((-2, -1))
                        per_total = per + self._vis_weight * vis_err
                    else:
                        per_total = per
                else:
                    y4 = target.reshape(b, self._times, per_t, -1)
                    base_ell = (
                        torch.zeros(b, device=leaf.device, dtype=torch.float64)
                        if ell is None
                        else ell.double()
                    )
                    pair_losses: list[Tensor] = []
                    for i in range(self._times - 1):
                        for j in range(i + 1, self._times):
                            tau_ij = base_ell + math.log2(j - i)
                            with k_ctx:
                                y_hat = pred.predict(h4[:, i], tau_ij).to(target.dtype)
                            pair_losses.append(
                                (y_hat - y4[:, j]).square().mean((-2, -1))
                            )
                    per = torch.stack(pair_losses, dim=0).mean(0)
                    if self._vis_weight > 0.0:
                        with k_ctx:
                            vis_hat = pred.reconstruct(leaf).to(target.dtype)
                        vis_err = (vis_hat - target).square().mean((-2, -1))
                        per_total = per + self._vis_weight * vis_err
                    else:
                        per_total = per
                per_total = torch.where(valid, per_total, 0.0)
                energy = weight * per_total.sum()
                loss_stat = per_total.detach().sum() / n.clamp(min=1)
            else:
                score_mask = act["pred_mask"] if self._two_stack else hidden
                # Pre-mask target on invalid rows (and un-scored slots when vis_weight==0)
                # so NaNs there cannot poison gradients via 0 * NaN.
                scored = rows(valid, act["y"])
                if self._vis_weight <= 0.0:
                    scored = scored & score_mask[..., None]
                target = torch.where(scored, act["y"].detach(), 0.0)
                y_hat = self._predict_transformer(pred, leaf, hidden, ell)
                sq = (y_hat - target).square().mean(-1)
                err = torch.where(score_mask, sq, 0.0)
                per = err.sum(1) / score_mask.sum(1).clamp(min=1)
                per_valid = torch.where(valid, per, 0.0)
                energy = weight * per_valid.sum()
                loss_stat = per_valid.detach().sum() / n.clamp(min=1)
                if self._vis_weight > 0.0:
                    vis = ~score_mask
                    vis_row = valid & vis.any(1)
                    if bool(vis_row.any()):
                        n_vis, weight_vis = _count(vis_row, act["h"])
                        vis_err = torch.where(vis, sq, 0.0)
                        vis_per = vis_err.sum(1) / vis.sum(1).clamp(min=1)
                        vis_valid = torch.where(vis_row, vis_per, 0.0)
                        energy = (
                            energy + self._vis_weight * weight_vis * vis_valid.sum()
                        )
                        loss_stat = loss_stat + self._vis_weight * (
                            vis_valid.detach().sum() / n_vis.clamp(min=1)
                        )
            # Local autograd inside PAPredictorNode from detached leaf h_ctx.
            g_in, *g_theta = torch.autograd.grad(
                energy, [leaf, *params], materialize_grads=True
            )
        self.prev.send(g_in)
        self.stats.send({"loss": loss_stat.float(), "time": act["time"]})
        if learn:
            self.optimizer.step_([g / self._b for g in g_theta], tick.elapsed)


# -- network & optimizers -------------------------------------------------------


def make_optimizers(
    vae: TubeletVAE,
    mods: JEPAModules,
    conf: RunConf,
    *,
    lr: float,
    warmup: int,
    steps: int,
    pa_lr: float | None = None,
    enc_width: int | None = None,
) -> dict[str, Optimizer]:
    """Per-node ``CosineAdamW`` matching ``pa.py``'s AdamW + muP + ``iid.lr_at``.

    When ``enc_width`` is omitted, infers the actual width from ``mods.encoder``;
    raises ``ValueError`` if an explicit ``enc_width`` disagrees with it."""
    lr_pa = lr if pa_lr is None else pa_lr
    width = pa.encoder_width(mods, enc_width)
    mult = pa.mup_mults(mods, width) if conf.model.param == "mup" else {}
    return {
        "vae": CosineAdamW(lr=lr, warmup=warmup, steps=steps),
        "pa_enc": CosineAdamW(lr=lr_pa, warmup=warmup, steps=steps, scale=mult),
        "pa_pred": CosineAdamW(lr=lr_pa, warmup=warmup, steps=steps, scale=mult),
    }


class VAEPAPC(mujou.Network):
    """Joint VAE -> PA as a 3-node PC-ALM network (module docstring)."""

    def __init__(
        self,
        vae: TubeletVAE,
        mods: JEPAModules,
        *,
        batch: int,
        frames: int,
        size: int,
        heads: int,
        times: int,
        tau: pc.TimeConstants,
        optimizers: Mapping[str, Optimizer],
        learn_interval: float | None,
        pullback: bool = False,
        causal: bool = False,
        final_ln: bool = True,
        scaled: bool = False,
        vis_weight: float = 0.0,
        lookahead: bool = False,
        two_stack: bool = False,
        checkpoint_blocks: bool = False,
        beta: float = 1.0,
        amp_bf16: bool = False,
        compile_model: bool = False,
        device: Device = "cpu",
    ) -> None:
        super().__init__()
        if lookahead and two_stack:
            raise ValueError("lookahead and two_stack are mutually exclusive")
        encoder = mods.encoder
        predictor = mods.predictor
        assert isinstance(encoder, (TokenEncoder, PAEncoder))
        assert isinstance(predictor, (Predictor, LinearKoopmanPredictor))
        linear_pred = isinstance(predictor, LinearKoopmanPredictor)
        if linear_pred and two_stack:
            raise ValueError(
                "LinearKoopmanPredictor and two_stack are mutually exclusive"
            )
        if compile_model:
            _prepare_compile_runtime(torch.device(device))
        self._device_obj = torch.device(device)
        self.vae_mod = vae
        self.mods = mods
        self.tau = tau
        dtype = vae.log_sigma.dtype
        g = size // vae.shape.patch
        x_frames = frames + (TUBELET if lookahead else 0)
        n_hid = (
            tok_vae.PA_GRID * tok_vae.PA_GRID
            if lookahead
            else (frames // TUBELET) * tok_vae.PA_GRID * tok_vae.PA_GRID
        )
        self.inp = PAInput(
            x=TensorSpec((batch, x_frames, 3, size, size), torch.uint8),
            u=TensorSpec((batch, frames, 3, size, size), dtype),
            eps=TensorSpec((batch, frames // TUBELET, g, g, vae.shape.channels), dtype),
            hidden=TensorSpec((batch, n_hid), torch.bool),
            batch=batch,
            period=tau.period,
            two_stack=two_stack,
            device=device,
        )
        self.vae = VAENode(
            vae,
            in_spec=self.inp.act_spec,
            tau=tau,
            optimizer=optimizers["vae"],
            learn_interval=learn_interval,
            pullback=pullback,
            lookahead=lookahead,
            beta=beta,
            amp_bf16=amp_bf16,
            compile_model=compile_model,
            device=device,
        )
        self.pa_enc = PAEncoderNode(
            encoder,
            heads=heads,
            times=times,
            tok_spec=self.vae.tok_spec,
            tau=tau,
            optimizer=optimizers["pa_enc"],
            learn_interval=learn_interval,
            causal=causal,
            final_ln=final_ln,
            linear_pred=linear_pred,
            lookahead=lookahead,
            checkpoint_blocks=checkpoint_blocks,
            amp_bf16=amp_bf16,
            compile_model=compile_model,
            device=device,
        )
        self.pa_pred = PAPredictorNode(
            predictor,
            times=times,
            act_spec=self.pa_enc.act_spec,
            tau=tau,
            optimizer=optimizers["pa_pred"],
            learn_interval=learn_interval,
            scaled=scaled,
            vis_weight=vis_weight,
            lookahead=lookahead,
            amp_bf16=amp_bf16,
            compile_model=compile_model,
            device=device,
        )
        self.inp.next.connect(self.vae.prev)
        self.vae.next.connect(self.pa_enc.prev)
        self.pa_enc.next.connect(self.pa_pred.prev)
        self.prev = self.inp.prev
        self.vae_stats = self.vae.stats
        self.pa_stats = self.pa_pred.stats
        if compile_model:
            self._warmup_compile()

    def _warmup_compile(self) -> None:
        """Warm up all per-node compiled graphs sequentially on the main thread
        so ``mujou`` worker threads never trigger lazy Triton/Inductor init."""
        dev = self._device_obj
        x_spec = self.inp.act_spec.field("x", TensorSpec)
        hid_spec = self.inp.act_spec.field("hidden", TensorSpec)
        ell_spec = self.inp.act_spec.field("ell", TensorSpec)
        x_full = x_spec.zeros(device=dev)
        x_in = x_full[:, : self.vae._in_frames]
        hid = hid_spec.zeros(device=dev)
        hid[:, ::2] = True
        ell = ell_spec.zeros(device=dev)
        dt = self.vae.vae.log_sigma.dtype

        # 1. VAENode inference & autograd paths.
        with torch.no_grad(), self.vae._ctx():
            _ = self.vae._posterior_fn(self.vae.vae, x_in)
            if self.vae._two_stack:
                _ = self.vae._posterior_fn(self.vae.vae, x_full)
            if self.vae._lookahead:
                _ = self.vae._posterior_fn(
                    self.vae.vae, x_full[:, self.vae._in_frames :]
                )
        with torch.enable_grad():
            with self.vae._ctx():
                mu_r, lv_r = self.vae._posterior_fn(self.vae.vae, x_in)
            z = mu_r.to(dt) + lv_r.to(dt) * 0.0
            with self.vae._ctx():
                y_r = self.vae._decode_fn(self.vae.vae, z).to(dt)
            torch.autograd.grad(y_r.sum(), self.vae._params, allow_unused=True)

        # 2. PAEncoderNode inference & autograd paths.
        tok_dummy = self.vae.tok_spec.field("tokens", TensorSpec).zeros(device=dev)[
            :, : self.pa_enc._in_toks
        ]
        with torch.no_grad():
            _ = self.pa_enc._encode_visible(tok_dummy, hid)
        with torch.enable_grad():
            h_enc = self.pa_enc._encode_visible(tok_dummy, hid)
            torch.autograd.grad(h_enc.sum(), self.pa_enc._params, allow_unused=True)

        # 3. PAPredictorNode inference & autograd path.
        if isinstance(self.pa_pred.predictor, Predictor):
            h_dummy = (
                self.pa_enc.act_spec.field("h", TensorSpec)
                .zeros(device=dev)
                .requires_grad_()
            )
            ell_arg = ell if self.pa_pred._scaled else None
            with torch.enable_grad():
                y_hat = self.pa_pred._predict_transformer(
                    self.pa_pred.predictor, h_dummy, hid, ell_arg
                )
                torch.autograd.grad(
                    y_hat.sum(),
                    [h_dummy, *self.pa_pred._params],
                    allow_unused=True,
                )

        if dev.type == "cuda":
            torch.cuda.empty_cache()


# -- P3 training loop (i.i.d. batches via mujou.run_manually) -------------------


def train(
    conf: RunConf,
    out: Path,
    *,
    root: Path,
    hires_data: str,
    shape: Shape,
    arm: str,
    lr: float,
    steps: int,
    batch: int,
    warmup: int,
    log_every: int = 100,
    vae_width: int = tok_vae.WIDTH,
    pred_width: int = PRED_WIDTH,
    pred_blocks: int = PRED_BLOCKS,
    val_count: int | None = None,
    held_count: int | None = None,
    checkpoint_blocks: bool = False,
    pa_lr: float | None = None,
    s_max: int = S_MAX,
    vis_weight: float = 0.0,
    pullback: bool = False,
    causal: bool = False,
    layer_scale: float | None = None,
    final_ln: bool = True,
    beta: float = 1.0,
    norm: str = "pre",
    enc_width: int | None = None,
    enc_blocks: int | None = None,
    enc_mask_token: bool = False,
    precision: str = "fp32",
    compile_model: bool = False,
) -> None:
    """Learn VAE + PA jointly via PC-ALM (``VAEPAPC`` + ``mujou.run_manually``)
    on i.i.d. 128 px stacks, writing the exact same checkpoint/log layout as
    ``exp.vision.pa.train`` for direct apples-to-apples comparison."""
    from exp.vision.fnd_val import HELD_COUNT, VAL_COUNT

    if arm not in ARMS:
        raise ValueError(f"arm is one of {list(ARMS)}, not {arm!r}")
    if norm not in NORMS:
        raise ValueError(f"norm is one of {list(NORMS)}, not {norm!r}")
    if not (0.0 <= beta < math.inf):
        raise ValueError(f"beta must be finite and >= 0, got {beta!r}")
    if enc_blocks is not None and enc_blocks < 1:
        raise ValueError(f"enc_blocks must be >= 1, got {enc_blocks}")
    conf = pa.resolve_conf(conf, enc_width)
    dev = torch.device(conf.device)
    t, m = conf.data.tours, conf.model
    times, grid = t.frames // fnd_jepa.TUBELET, t.size // m.patch
    total_blocks = 4 * m.blocks if enc_blocks is None else enc_blocks
    heads, seed, stamps = m.head_count, conf.seed, ckpt_steps(steps)
    g2 = arm == "G2"
    lookahead = arm == "Ls"
    linear_pred = arm in ("D1", "Ds", "Ls")
    causal_eff = causal or arm in ("D1", "Ds")
    scaled = arm in ("Es", "Fs", "Ds", "Ls", "Gs", "G2")
    extrap = arm in ("E1", "Es")
    future = arm in ("F1", "Fs")
    general = arm in ("G", "Gs")
    data = hires_conf(to_dict(conf), hires_data, conf.device)
    val = pa.pa_val(
        root,
        data,
        arm,
        times=times,
        grid=grid,
        count=VAL_COUNT if val_count is None else val_count,
        held=HELD_COUNT if held_count is None else held_count,
        s_max=s_max,
    )
    pics = val.held[
        torch.linspace(0, len(val.held) - 1, pa.PICTURE_STACKS).round().long()
    ]
    tau = default_tau()
    learn_interval = STEPS_PER_BATCH * tau.period
    settings: dict[str, Any] = {
        "learner": "pc-alm",
        "hops": HOPS,
        "steps_per_batch": STEPS_PER_BATCH,
        "tau": {"h": tau.h, "lam": tau.lam, "r": tau.r, "period": tau.period},
        "learn_interval": learn_interval,
        "vae": {"shape": asdict(shape), "width": vae_width},
        "hires_data": hires_data,
        "size": pa.SIZE,
        "arm": arm,
        "times": times,
        "grid": grid,
        "token_dim": pa.TOKEN_DIM,
        "predictor": {"width": pred_width, "blocks": pred_blocks},
        "lr": lr,
        "pa_lr": lr if pa_lr is None else pa_lr,
        "s_max": s_max if scaled else 1,
        "vis_weight": vis_weight,
        "pullback": pullback,
        "causal": causal_eff,
        "layer_scale": layer_scale,
        "final_ln": final_ln,
        "linear_pred": linear_pred,
        "beta": beta,
        "norm": norm,
        "enc_width": m.width,
        "enc_blocks": total_blocks,
        "enc_mask_token": enc_mask_token,
        "precision": precision,
        "compile": compile_model,
        "steps": steps,
        "batch": batch,
        "warmup": warmup,
        "ckpt_steps": stamps,
        "checkpoint_blocks": checkpoint_blocks,
        "determinism": pa.configure_precision(conf.device, precision),
    }
    prov = of_diagnosis({})
    settings["provenance"] = {k: v for k, v in prov.items() if k != "settings"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(to_dict(conf), sort_keys=False))
    (out / "pa.json").write_text(json.dumps(settings, indent=1))

    vae = tok_vae.build(shape, seed=seed, device=conf.device, width=vae_width)
    mods = pa.build(
        conf,
        seed=seed,
        pred_width=pred_width,
        pred_blocks=pred_blocks,
        layer_scale=layer_scale,
        linear_pred=linear_pred,
        norm=norm,
        enc_width=m.width,
        enc_blocks=total_blocks,
        enc_mask_token=enc_mask_token,
    )
    opts = make_optimizers(
        vae, mods, conf, lr=lr, warmup=warmup, steps=steps, pa_lr=pa_lr,
        enc_width=m.width,
    )  # fmt: skip
    net = VAEPAPC(
        vae,
        mods,
        batch=batch,
        frames=t.frames,
        size=pa.SIZE,
        heads=heads,
        times=times,
        tau=tau,
        optimizers=opts,
        learn_interval=learn_interval,
        pullback=pullback,
        causal=causal_eff,
        final_ln=final_ln,
        scaled=scaled,
        vis_weight=vis_weight,
        lookahead=lookahead,
        two_stack=g2,
        checkpoint_blocks=checkpoint_blocks,
        beta=beta,
        amp_bf16=precision == "bf16",
        compile_model=compile_model,
        device=conf.device,
    )
    units = Units(data, root, "all", seed=seed + DRAW_SEED)
    mask_gen = torch.Generator().manual_seed(seed + MASK_SEED)
    spacing_gen = torch.Generator().manual_seed(seed + SPACING_SEED)
    noise = torch.Generator(device=dev).manual_seed(seed + NOISE_SEED)
    timed = (
        False
        if (extrap or future or general or g2 or linear_pred)
        else fnd_jepa.ARMS[arm].timed
    )
    g = pa.SIZE // shape.patch
    ones = torch.ones(batch, dtype=torch.bool, device=dev)
    zero_ell = torch.zeros(batch, dtype=torch.float64)
    dense_mask = torch.zeros(batch, times, grid * grid, dtype=torch.bool)
    dense_mask[:, 1:] = True
    dense_mask_flat = dense_mask.reshape(batch, -1)
    lookahead_mask = torch.ones(batch, grid * grid, dtype=torch.bool)

    def draw() -> tuple[Tensor, Tensor | None, Tensor, Tensor | None, Tensor]:
        if g2:
            _, deltas, ell_g2, enc_hidden, pred_mask = pa.draw_g2_masks(
                batch, times, grid, s_max, mask_gen
            )
            x, x_target = pa.draw_stack_pairs(units, deltas)
            return x, x_target, enc_hidden, pred_mask, ell_g2
        if lookahead:
            lags = draw_lags(batch, 1, s_max, spacing_gen)
            x_in, x_fut = pa.draw_lookahead(units, lags)
            return (
                torch.cat([x_in, x_fut], dim=1),
                None,
                lookahead_mask,
                None,
                lags.double().log2(),
            )
        if scaled:
            sp = draw_lags(batch, 1, s_max, spacing_gen)
            x = pa.draw_tubelet_spaced(units, sp)
            ell = sp.double().log2()
        else:
            x = units.draw(batch)
            ell = zero_ell
        if extrap:
            hidden = pa.draw_extrap_masks(batch, times, grid, mask_gen)
        elif future:
            hidden = pa.draw_future_masks(batch, times, grid, mask_gen)
        elif general:
            hidden = pa.draw_general_masks(batch, times, grid, mask_gen)
        elif linear_pred:
            hidden = dense_mask_flat
        else:
            hidden = fnd_jepa.draw_masks(batch, times, grid, timed, mask_gen)[0]
        return x, None, hidden, None, ell

    start = time.monotonic()
    val_log = (out / "val.jsonl").open("w")
    (out / "recon").mkdir(exist_ok=True)

    def save(step: int) -> None:
        frame = step * batch
        ckpt.save_eval(
            out,
            program="pa_pc",
            group="iid",
            t=round(frame * conf.time.frame, 6),
            frame=frame,
            modules={"vae": vae, **mods.modules()},
        )
        row = pa.val_rows(
            vae,
            mods,
            val,
            heads=heads,
            times=times,
            scaled=scaled,
            pullback=pullback,
            causal=causal_eff,
            final_ln=final_ln,
            beta=beta,
            precision=precision,
        )
        val_log.write(
            json.dumps({"step": step, **row, "sec": time.monotonic() - start}) + "\n"
        )
        val_log.flush()
        write_png(out / "recon" / f"{step:06d}.png", tok_vae.picture(vae, pics))

    keys = ("loss", "elbo", "pa", "nll", "kl", "sq", "hidden")
    acc = torch.zeros(len(keys), dtype=torch.float64)
    n, wait = 0, 0.0
    log = (out / "train.jsonl").open("w")
    with mujou.run_manually(net) as run, ThreadPoolExecutor(1) as pool:
        run.step(tau.period)  # advance clock > 0 before first write
        nxt = pool.submit(draw)
        for step in range(steps):
            if step in stamps:
                save(step)
            t0 = time.monotonic()
            x, x_target, hidden, pred_mask, ell = nxt.result()
            wait += time.monotonic() - t0
            nxt = pool.submit(draw)
            x, hidden = x.to(dev, non_blocking=True), hidden.to(dev)
            ell_dev = ell.to(dev)
            u = torch.rand(
                (len(x), t.frames, 3, pa.SIZE, pa.SIZE), generator=noise, device=dev
            )
            eps = torch.randn(
                len(x),
                t.frames // TUBELET,
                g,
                g,
                shape.channels,
                generator=noise,
                device=dev,
            )
            sample: dict[str, Any] = {
                "x": x,
                "u": u,
                "eps": eps,
                "hidden": hidden,
                "ell": ell_dev,
                "mask": ones,
                "reset": ones,
            }
            if g2:
                assert x_target is not None and pred_mask is not None
                sample["x_target"] = x_target.to(dev, non_blocking=True)
                sample["pred_mask"] = pred_mask.to(dev)
            run.write({net.prev: sample})
            for _ in range(STEPS_PER_BATCH):
                run.step(tau.period)
            vs = run.read(net.vae_stats)
            ps = run.read(net.pa_stats)
            elbo_v, pa_v = float(vs["elbo"]), float(ps["loss"])
            row_vals = [
                elbo_v + pa_v,
                elbo_v,
                pa_v,
                float(vs["nll"]),
                float(vs["kl"]),
                float(vs["sq"]),
                float(hidden.float().mean()),
            ]
            acc += torch.tensor(row_vals, dtype=torch.float64)
            n += 1
            if (step + 1) % log_every == 0 or step + 1 == steps:
                means = (acc / n).tolist()
                if not all(map(math.isfinite, means)):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                rec: dict[str, Any] = {
                    "step": step + 1,
                    **dict(zip(keys, means, strict=True)),
                    "log_sigma": float(vae.log_sigma.detach()),
                    "sec": time.monotonic() - start,
                    "draw_sec": wait,
                }
                if dev.type == "cuda":
                    rec["max_mem"] = torch.cuda.max_memory_allocated(dev) / 2**30
                log.write(json.dumps(rec) + "\n")
                log.flush()
                acc.zero_()
                n, wait = 0, 0.0
    save(steps)
    log.close()
    val_log.close()


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m exp.vision.pa_pc")
    ap.add_argument("--hires-data", required=True)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--shape", choices=list(SHAPES), required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--pa-lr", type=float)
    ap.add_argument("--s-max", type=int, default=S_MAX)
    ap.add_argument("--vis-weight", type=float, default=0.0)
    ap.add_argument("--pullback", action="store_true")
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--layer-scale", type=float)
    ap.add_argument("--no-final-ln", action="store_true")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--norm", choices=NORMS, default="pre")
    ap.add_argument("--enc-width", type=int)
    ap.add_argument("--enc-blocks", type=int)
    ap.add_argument("--enc-mask-token", action="store_true")
    ap.add_argument("--precision", choices=pa.PRECISIONS, default="fp32")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--vae-width", type=int, default=tok_vae.WIDTH)
    ap.add_argument("--pred-width", type=int, default=PRED_WIDTH)
    ap.add_argument("--pred-blocks", type=int, default=PRED_BLOCKS)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--patch", type=int, default=pa.PATCH)
    ap.add_argument("--val-count", type=int)
    ap.add_argument("--held-count", type=int)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--checkpoint-blocks", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    d = v16_config() if a.config is None else yaml.safe_load(a.config.read_text())
    d["device"] = a.device
    d["model"]["patch"] = a.patch
    d["seed"] = a.seed
    train(
        from_dict(d),
        a.out,
        root=a.root or tours_root(a.hires_data),
        hires_data=a.hires_data,
        shape=SHAPES[a.shape],
        arm=a.arm,
        lr=a.lr,
        steps=a.steps,
        batch=a.batch,
        warmup=a.warmup,
        log_every=a.log_every,
        vae_width=a.vae_width,
        pred_width=a.pred_width,
        pred_blocks=a.pred_blocks,
        val_count=a.val_count,
        held_count=a.held_count,
        checkpoint_blocks=a.checkpoint_blocks,
        pa_lr=a.pa_lr,
        s_max=a.s_max,
        vis_weight=a.vis_weight,
        pullback=a.pullback,
        causal=a.causal,
        layer_scale=a.layer_scale,
        final_ln=not a.no_final_ln,
        beta=a.beta,
        norm=a.norm,
        enc_width=a.enc_width,
        enc_blocks=a.enc_blocks,
        enc_mask_token=a.enc_mask_token,
        precision=a.precision,
        compile_model=a.compile,
    )
    return a.out


if __name__ == "__main__":
    main()
