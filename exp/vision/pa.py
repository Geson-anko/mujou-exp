r"""The second level of the VAE -> PA stage (``plans/vae-pa.md`` 2.3, 2.4,
8, 9.3; P1, and ``plans/vae-pa-v2.md``): the predictive architecture (PA)
that completes the hidden tokens of the VAE's latent space, learned together
with the VAE (``tok_vae``) in one step, no SIGReg, no EMA.

**One step** (``joint_terms``): a batch of 128 px stacks drawn i.i.d. from
the training videos (``iid.Units`` of ``"all"`` on the 128 px data,
``hi128.hires_conf``) -> the VAE's negative $\beta$-ELBO $-\mathcal{L}_\beta$
a stack (``tok_vae.neg_elbo`` with ``--beta``, default 1.0) -> its $\mu$
detached and merged (``tok_vae.merge``: 256 tokens x 32, optionally
pullback-scaled) -> PA's loss under the arm's masks. The loss is

$$L = -\mathcal{L}_\beta / D + L_{\mathrm{PA}},$$

$D$ = 393216 the values of a stack (the $\beta$-ELBO a dimension), one
backward, one AdamW. $\mu$ enters PA detached, so the VAE's gradient is that
of its $\beta$-ELBO alone and PA's of its loss alone (the targets move as
the VAE learns; PA cannot move them).

**The encoder** is either ``TokenEncoder`` (the anchor ViT via
``jepa.build_jepa`` when ``--norm pre`` and block count equals
``4 * model.blocks``, preserving v1 backward compatibility) or ``PAEncoder``
built from ``PANormBlock`` when ``--norm`` is in ``NORMS`` (``pre``,
``peri``, ``hybrid``, ``pre-qk``) or ``--enc-blocks`` overrides the default
block count. Width can be scaled via ``--enc-width`` (with muP scaling). The
patch embedding is ``MuEmbed``: a ``Linear`` 32 -> ``enc_width`` (LeCun's
truncated normal of ``seed + fnd_jepa.EMBED_SEED``, zero bias, muP's input)
plus ``jepa.sincos_3d`` (and an entry ``RMSNorm`` for ``norm='peri'``). The
context side passes only the visible tokens (``encode_encoder`` with
``keep``).

**The predictor** is ``Predictor`` (default width ``PRED_WIDTH`` = 256,
``PRED_BLOCKS`` = 4 blocks, ``fnd_jepa.complete``) or
``LinearKoopmanPredictor`` (for arms ``D1``/``Ds``/``Ls``).

**PA's loss** (``pa_terms``): $L_{\mathrm{PA}} = \frac1B \sum_b
\frac{1}{|U_b|} \sum_{\omega \in U_b} \frac{1}{32} \lVert \hat y_{b,\omega}
- y_{b,\omega} \rVert^2$, $y$ the tokens (the input's own), $U_b$ the hidden
positions; the visible targets take no part unless ``vis_weight > 0``.

**The masks** cover the foundation's multi-block (``T0``, ``S1``), temporal
extrapolation (``E1``, ``Es``, ``F1``, ``Fs``), linear-Koopman dense/lookahead
(``D1``, ``Ds``, ``Ls``), and v2 generalized spatio-temporal masks ``G`` /
``Gs`` (``draw_general_masks``: equal 1/3 forward extrapolation, backward
extrapolation, and all-time spatial tube with zero middle-time interpolation;
``Gs`` draws tubelet spacing up to ``--s-max``).

**A run** (``train``): AdamW (0.9, 0.999), no weight decay (muP multipliers
of PA via ``mup_mults``; 1 of the VAE), warmup and cosine of ``iid.lr_at``;
checkpoints (VAE and PA in one file) of ``jepa_iid.ckpt_steps``. At each,
``val.jsonl`` logs ``PAVal`` metrics (``val_loss``, ``val_nll``, ``val_kl``,
``val_mse``, ``kl_channels``, ``used``, ``log_sigma``, ``val_pred``,
``val_rel``, ``y_var``, ``rank``) and ``recon/<step>.png``.

**The codes of a checkpoint**:
- ``fnd_dyn encode --places <name> <fn> <ckpt> --pca --hires-data <dv>``:
  ``h_fn`` (``(B, 256 * enc_width)``; ``<PA ckpt>,<VAE ckpt>`` for
  ``init-h@vae``), ``vae_fn`` (``(B, 8192)``), and ``state_fn`` (for ``Ls``).
- ``fnd_guard now --places <name> <fn> <ckpt> --pca --hires-data <dv>``:
  ``h_halves`` (``(B, 128 * enc_width)``; supports ``<PA ckpt>,<VAE ckpt>``)
  and ``vae_halves`` (``(B, 128 * 32)``), keeping only ``half_keep(half)``
  with strictly zero opposite-half leakage::

    python -m exp.vision.pa --hires-data <dv> --shape t16c32 --arm Gs --lr 1e-4 \
        --beta 1.0 --norm peri --enc-width 512 --enc-blocks 16 \
        --steps 6000 --out runs/vae-pa/t16c32-Gs-peri-w512-b16 [--batch 128] \
        [--seed 0] [--checkpoint-blocks]
"""

import argparse
import json
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, override

import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from exp.lib import ckpt
from exp.lib.metrics import effective_rank
from exp.lib.png import write_png
from exp.lib.provenance import configure_determinism, of_diagnosis
from exp.lib.randproj import gaussian_projection
from exp.lib.tours.stacks import tours_root
from exp.lib.tours.walking_tours import videos
from exp.lib.video_io import U8Reader
from exp.vision import fnd_jepa, tok_vae
from exp.vision.compose import from_dict, to_dict
from exp.vision.dyn_eval import DynConf, split_videos
from exp.vision.fnd_jepa import attend, context_index
from exp.vision.hi128 import hires_conf
from exp.vision.iid import DRAW_SEED, NOISE_SEED, Units, draw_lags, lr_at
from exp.vision.jepa import (
    PRED_BLOCKS,
    PRED_WIDTH,
    PREDICTOR_SEED,
    R_SEED,
    FixedProj,
    JEPAModules,
    Predictor,
    TokenEncoder,
    build_jepa,
    jepa_mup_lr,
    sincos_1d,
    sincos_3d,
    take,
)
from exp.vision.jepa_iid import MASK_SEED, ckpt_steps, v16_config
from exp.vision.models import INIT_STD, MLP_RATIO, Block, PatchEmbed
from exp.vision.schema.model import BASE_WIDTH, HEAD_DIM
from exp.vision.schema.run import RunConf
from exp.vision.tok_vae import SHAPES, TUBELET, Shape, TubeletVAE

__all__ = [
    "ARMS",
    "NORMS",
    "PATCH",
    "PRECISIONS",
    "RMS_EPS",
    "SIZE",
    "S_MAX",
    "TOKEN_DIM",
    "LinearKoopmanPredictor",
    "MuEmbed",
    "PAEncoder",
    "PANormBlock",
    "PAVal",
    "PAViTPart",
    "build",
    "configure_precision",
    "draw_extrap_masks",
    "draw_future_masks",
    "draw_g2_masks",
    "draw_general_masks",
    "draw_lookahead",
    "draw_stack_pairs",
    "draw_tubelet_spaced",
    "encode_encoder",
    "encode_pa",
    "encoder_width",
    "h_fn",
    "h_halves",
    "has_enc_mask_token",
    "joint_backward",
    "joint_terms",
    "load",
    "main",
    "mup_mults",
    "pa_terms",
    "pa_val",
    "pullback_scale",
    "resolve_conf",
    "state_fn",
    "train",
    "vae_fn",
    "vae_halves",
    "val_rows",
]

type HalfFn = Callable[[Tensor, str], Tensor]

PATCH = 8  # the anchor's patch (job_recipe.sh --patch 8): its grid, its blocks' draw
TOKEN_DIM = 32  # a token of PA (tok_vae: 8192 a stack over 256 tokens)
ARMS = ("T0", "S1", "E1", "Es", "F1", "Fs", "D1", "Ds", "Ls", "G", "Gs", "G2")
NORMS = ("pre", "peri", "hybrid", "pre-qk")
PRECISIONS = ("fp32", "tf32", "bf16")
RMS_EPS = 1e-6


def configure_precision(device: str, precision: str = "fp32") -> dict[str, Any]:
    """Configure determinism and matmul/autocast precision for ``device``.

    Raises:
        ValueError: ``precision`` is not of ``PRECISIONS``.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision is one of {list(PRECISIONS)}, not {precision!r}")
    det = configure_determinism(device)
    if precision in ("tf32", "bf16") and device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        det["matmul_tf32"] = True
        det["cudnn_tf32"] = True
    return {**det, "precision": precision}


def _autocast(device: torch.device, precision: str) -> Any:
    return (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if precision == "bf16"
        else nullcontext()
    )


S_MAX = (
    64  # largest tubelet spacing of Es (2*s frames between tubelets -> up to 25.6 s)
)
SPACING_SEED = 31  # added to seed for Es spacings
SIZE = 128  # the VAE's stacks
VAE_VAL_SEED = 4311  # the noise of the VAE's validation numbers
USED_KL = 0.01  # nats: a channel whose mean KL is above it is used
PICTURE_STACKS = 4  # the held stacks of recon/<step>.png


def draw_extrap_masks(b: int, times: int, grid: int, gen: torch.Generator) -> Tensor:
    """Time-symmetric temporal extrapolation masks ``(b, times * grid^2)`` bool
    (True hidden): uniformly picks future-half ``{2,3}``, past-half ``{0,1}``,
    future-last ``{3}`` or past-first ``{0}`` (whole timesteps hidden, so no
    same-time spatial copying is possible and at least 2 timesteps are always
    visible)."""
    if times != 4:
        raise ValueError(f"draw_extrap_masks expects times=4, got {times}")
    patterns = torch.tensor(
        [
            [False, False, True, True],
            [True, True, False, False],
            [False, False, False, True],
            [True, False, False, False],
        ],
        dtype=torch.bool,
    )
    idx = torch.randint(len(patterns), (b,), generator=gen)
    time_mask = patterns[idx]  # (b, 4)
    return time_mask[:, :, None].expand(b, times, grid * grid).reshape(b, -1)


def draw_future_masks(b: int, times: int, grid: int, gen: torch.Generator) -> Tensor:
    """Future-only temporal extrapolation masks ``(b, times * grid^2)`` bool
    (True hidden): uniformly hides future-half ``{2,3}`` or future-last ``{3}``
    so visible tokens always form a causal prefix ``{0,1}`` or ``{0,1,2}``."""
    if times != 4:
        raise ValueError(f"draw_future_masks expects times=4, got {times}")
    patterns = torch.tensor(
        [
            [False, False, True, True],
            [False, False, False, True],
        ],
        dtype=torch.bool,
    )
    idx = torch.randint(len(patterns), (b,), generator=gen)
    time_mask = patterns[idx]  # (b, 4)
    return time_mask[:, :, None].expand(b, times, grid * grid).reshape(b, -1)


def draw_general_masks(b: int, times: int, grid: int, gen: torch.Generator) -> Tensor:
    r"""General spatio-temporal prediction masks ``(b, times * grid^2)`` bool
    (True hidden, time-major) without middle-time interpolation.

    Each sample independently picks with equal probability $1/3$:
    (a) forward temporal extrapolation ($k \sim \{1, \dots, T-1\}$, hide $t \ge k$);
    (b) backward temporal extrapolation ($k \sim \{1, \dots, T-1\}$, hide $t < k$);
    (c) all-time spatial tube (a contiguous rectangle $(r_0:r_0+h, c_0:c_0+w)$
        with $h w \in [\lceil 0.25 g^2 \rceil, \lfloor 0.75 g^2 \rfloor] \cap
        [1, g^2 - 1]$ hidden simultaneously across all $t$).

    Raises:
        ValueError: ``b < 0``, ``times < 2``, or ``grid < 2``.
    """
    if b < 0 or times < 2 or grid < 2:
        raise ValueError(
            f"draw_general_masks requires b >= 0, times >= 2, grid >= 2, "
            f"got b={b}, times={times}, grid={grid}"
        )
    if b == 0:
        return torch.zeros(0, times * grid * grid, dtype=torch.bool)
    lo = max(1, math.ceil(0.25 * grid * grid))
    hi = min(grid * grid - 1, math.floor(0.75 * grid * grid))
    valid_hw = torch.tensor(
        [
            (h, w)
            for h in range(1, grid + 1)
            for w in range(1, grid + 1)
            if lo <= h * w <= hi
        ],
        dtype=torch.long,
    )
    kinds = torch.randint(3, (b,), generator=gen)
    ks = torch.randint(1, times, (b,), generator=gen)
    hw = valid_hw[torch.randint(len(valid_hw), (b,), generator=gen)]
    hs, ws = hw[:, 0], hw[:, 1]
    r0 = fnd_jepa.uniform_int(grid - hs + 1, gen)
    c0 = fnd_jepa.uniform_int(grid - ws + 1, gen)
    t_idx = torch.arange(times)[None, :]
    r_idx = torch.arange(grid)[None, :]
    fwd = (t_idx >= ks[:, None])[:, :, None, None].expand(b, times, grid, grid)
    bwd = (t_idx < ks[:, None])[:, :, None, None].expand(b, times, grid, grid)
    in_r = (r_idx >= r0[:, None]) & (r_idx < (r0 + hs)[:, None])
    in_c = (r_idx >= c0[:, None]) & (r_idx < (c0 + ws)[:, None])
    tube = (in_r[:, :, None] & in_c[:, None, :])[:, None, :, :].expand(
        b, times, grid, grid
    )
    mask = torch.where(
        kinds[:, None, None, None] == 0,
        fwd,
        torch.where(kinds[:, None, None, None] == 1, bwd, tube),
    )
    return mask.reshape(b, -1)


def draw_g2_masks(
    b: int, times: int, grid: int, s_max: int, gen: torch.Generator
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""Generalized 2-stack dense spatiotemporal prediction masks for arm ``G2``.

    Each sample independently picks with equal probability $1/3$:
    - ``kind == 0`` (forward cross-stack): $\Delta = +d$,
      $\ell = +(\log_2 d + 1.0) > 0$, ``enc_hidden`` all ``False`` (encoder
      sees all $T g^2$ tokens), ``pred_mask`` all ``True`` (predict all tokens
      of the target stack).
    - ``kind == 1`` (backward cross-stack): $\Delta = -d$,
      $\ell = -(\log_2 d + 1.0) < 0$, ``enc_hidden`` all ``False``,
      ``pred_mask`` all ``True``.
    - ``kind == 2`` (all-time spatial tube): $\Delta = 0$, $\ell = 0.0$,
      ``enc_hidden == pred_mask`` is a contiguous spatial rectangle of area
      $h w \in [\lceil 0.25 g^2 \rceil, \lfloor 0.75 g^2 \rfloor] \cap
      [1, g^2 - 1]$ hidden across all $t \in \{0, \dots, T-1\}$.

    $d$ is log-uniform integer on $[1, s_{\max}]$:
    $\mathrm{clamp}(\mathrm{round}(\exp(u \log s_{\max})), 1, s_{\max})$.

    Returns:
        ``(kinds, deltas, ell, enc_hidden, pred_mask)`` with shapes
        ``(b,)`` long, ``(b,)`` long, ``(b,)`` float64,
        ``(b, times * grid^2)`` bool, and ``(b, times * grid^2)`` bool.

    Raises:
        ValueError: ``b < 1``, ``times < 2``, ``grid < 2``, or ``s_max < 1``.
    """
    if b < 1 or times < 2 or grid < 2 or s_max < 1:
        raise ValueError(
            f"draw_g2_masks requires b >= 1, times >= 2, grid >= 2, s_max >= 1, "
            f"got b={b}, times={times}, grid={grid}, s_max={s_max}"
        )
    kinds = torch.randint(3, (b,), generator=gen, dtype=torch.long)
    if s_max == 1:
        d = torch.ones(b, dtype=torch.long)
    else:
        u = torch.rand(b, generator=gen, dtype=torch.float64)
        d = (u * math.log(s_max)).exp().round().long().clamp(1, s_max)
    deltas = torch.where(kinds == 0, d, torch.where(kinds == 1, -d, 0))
    mag = d.double().log2() + 1.0
    ell = torch.where(kinds == 0, mag, torch.where(kinds == 1, -mag, 0.0))

    lo = max(1, math.ceil(0.25 * grid * grid))
    hi = min(grid * grid - 1, math.floor(0.75 * grid * grid))
    valid_hw = torch.tensor(
        [
            (h, w)
            for h in range(1, grid + 1)
            for w in range(1, grid + 1)
            if lo <= h * w <= hi
        ],
        dtype=torch.long,
    )
    hw = valid_hw[torch.randint(len(valid_hw), (b,), generator=gen)]
    hs, ws = hw[:, 0], hw[:, 1]
    r0 = fnd_jepa.uniform_int(grid - hs + 1, gen)
    c0 = fnd_jepa.uniform_int(grid - ws + 1, gen)
    r_idx = torch.arange(grid)[None, :]
    in_r = (r_idx >= r0[:, None]) & (r_idx < (r0 + hs)[:, None])
    in_c = (r_idx >= c0[:, None]) & (r_idx < (c0 + ws)[:, None])
    tube = (
        (in_r[:, :, None] & in_c[:, None, :])[:, None, :, :]
        .expand(b, times, grid, grid)
        .reshape(b, -1)
    )
    is_tube = (kinds == 2)[:, None]
    enc_hidden = torch.where(is_tube, tube, False)
    pred_mask = torch.where(is_tube, tube, True)
    return kinds, deltas, ell, enc_hidden, pred_mask


@torch.no_grad()
def pullback_scale(vae: TubeletVAE, eps: float = 1e-2) -> Tensor:
    r"""Per-channel RMS pixel sensitivity of ``vae.decoder`` at $z = 0$,
    normalized to RMS = 1 (detached, tubelet-local).

    Compensates for the isotropic KL prior stretching high-frequency texture
    channels to the same latent variance as macro luminance/color channels:
    $\lVert \tilde\mu - \hat{\tilde\mu} \rVert^2$ with $\tilde\mu_k = w_k \mu_k$
    matches the first-order decoder pullback metric $\lVert D(\mu) - D(\hat\mu)
    \rVert^2$ up to a scalar.
    """
    c = vae.shape.channels
    dev = vae.log_sigma.device
    dtype = vae.log_sigma.dtype
    eye = torch.eye(c, device=dev, dtype=dtype) * eps
    j = (vae.decoder(eye) - vae.decoder(-eye)) / (2.0 * eps)  # (C, 6, p, p)
    w = j.flatten(1).square().sum(1).sqrt()  # (C,)
    rms = w.square().mean().sqrt().clamp(min=1e-8)
    return w / rms


def _vae_tokens(vae: TubeletVAE, x: Tensor, *, pullback: bool) -> Tensor:
    mu = tok_vae.tokens(vae, x)
    if not pullback:
        return mu
    w = pullback_scale(vae)
    reps = mu.shape[-1] // len(w)
    return mu * w.repeat(reps)


def draw_tubelet_spaced(units: Units, spacing: Tensor) -> Tensor:
    """Draw ``len(spacing)`` stacks ``(B, 8, 3, S, S)`` u8 of 4 consecutive
    2-frame tubelets separated by ``2 * s`` frames (``s`` in ``spacing``).

    Every tubelet always consists of 2 consecutive frames (0.1 s apart) so the
    tubelet VAE sees the exact same distribution at every ``s``; at ``s = 1``
    the offsets ``[7, 6, 5, 4, 3, 2, 1, 0]`` match ``units.draw`` to the bit.
    """
    readers = units._readers
    lengths = units._lengths
    if not readers:
        raise ValueError("draw_tubelet_spaced requires Units of data='all'")
    s_max = int(spacing.max()) if len(spacing) else 1
    if len(spacing) and int(spacing.min()) < 1:
        raise ValueError(f"spacings must be >= 1, got {int(spacing.min())}")
    if 6 * s_max + 1 >= max(lengths):
        raise ValueError(f"tubelet spacing {s_max} fits in no video")
    firsts = torch.tensor([0, *lengths]).cumsum(0)
    out: list[Tensor] = []
    for s in spacing.tolist():
        span = 6 * s + 1
        while True:
            u = int(torch.randint(units.count, (1,), generator=units._gen))
            v = int(torch.searchsorted(firsts, torch.tensor(u), right=True)) - 1
            local = u - int(firsts[v])
            if local >= span:
                break
        offsets = torch.tensor(
            [6 * s + 1, 6 * s, 4 * s + 1, 4 * s, 2 * s + 1, 2 * s, 1, 0],
            dtype=torch.long,
        )
        out.append(readers[v][local - offsets])
    return torch.stack(out)


def draw_lookahead(units: Units, lags: Tensor) -> tuple[Tensor, Tensor]:
    """Draw ``len(lags)`` dense 8-frame stacks ``(B, 8, 3, S, S)`` u8 (``s=1``,
    matching evaluation identically) and their future 2-frame target tubelets
    ``(B, 2, 3, S, S)`` u8 at ``2 * delta`` frames past the stack end
    (``delta`` in ``lags`` >= 1, so zero frame overlap with the input stack)."""
    readers = units._readers
    lengths = units._lengths
    if not readers:
        raise ValueError("draw_lookahead requires Units of data='all'")
    d_max = int(lags.max()) if len(lags) else 1
    if len(lags) and int(lags.min()) < 1:
        raise ValueError(f"lookahead lags must be >= 1, got {int(lags.min())}")
    if 7 + 2 * d_max >= max(lengths):
        raise ValueError(f"lookahead lag {d_max} fits in no video")
    firsts = torch.tensor([0, *lengths]).cumsum(0)
    back = torch.arange(7, -1, -1, dtype=torch.long)
    xs: list[Tensor] = []
    futs: list[Tensor] = []
    for d in lags.tolist():
        after = 2 * d
        while True:
            u = int(torch.randint(units.count, (1,), generator=units._gen))
            v = int(torch.searchsorted(firsts, torch.tensor(u), right=True)) - 1
            local = u - int(firsts[v])
            if local >= 7 and local + after < lengths[v]:
                break
        xs.append(readers[v][local - back])
        fut_idx = torch.tensor([local + after - 1, local + after], dtype=torch.long)
        futs.append(readers[v][fut_idx])
    return torch.stack(xs), torch.stack(futs)


def draw_stack_pairs(units: Units, deltas: Tensor) -> tuple[Tensor, Tensor]:
    """Draw ``len(deltas)`` dense stack pairs ``(x, x_target)`` u8
    ``(B, frames, 3, S, S)`` from single training videos without crossing video
    boundaries, where ``x_target[i]`` is shifted by
    ``deltas[i] * frames * stride`` frames relative to ``x[i]`` (identical to
    ``x[i]`` when ``deltas[i] == 0``)."""
    readers = units._readers
    lengths = units._lengths
    if not readers:
        raise ValueError("draw_stack_pairs requires Units of data='all'")
    span = units._span
    step_frames = units._frames * units._stride
    max_abs = int(deltas.abs().max()) if len(deltas) else 0
    if span + max_abs * step_frames >= max(lengths):
        raise ValueError(f"stack offset {max_abs} fits in no video")
    firsts = torch.tensor([0, *lengths]).cumsum(0)
    back = torch.arange(units._frames - 1, -1, -1, dtype=torch.long) * units._stride
    xs: list[Tensor] = []
    targets: list[Tensor] = []
    for d in deltas.tolist():
        shift = d * step_frames
        lo = span + max(0, -shift)
        hi_pad = max(0, shift)
        while True:
            u = int(torch.randint(units.count, (1,), generator=units._gen))
            v = int(torch.searchsorted(firsts, torch.tensor(u), right=True)) - 1
            local = u - int(firsts[v])
            if local >= lo and local + hi_pad < lengths[v]:
                break
        x_i = readers[v][local - back]
        xs.append(x_i)
        targets.append(x_i if shift == 0 else readers[v][local + shift - back])
    return torch.stack(xs), torch.stack(targets)


def _apply_norm(norm: nn.Module | None, x: Tensor) -> Tensor:
    """Apply ``norm`` to ``x``, casting ``nn.RMSNorm`` inputs to weight dtype under autocast."""
    if norm is None:
        return x
    if (
        isinstance(norm, nn.RMSNorm)
        and norm.weight is not None
        and x.dtype != norm.weight.dtype
    ):
        return norm(x.to(norm.weight.dtype)).to(x.dtype)
    return norm(x)


class MuEmbed(PatchEmbed):
    """PA's embedding (module docstring): the tokens ``(B, T P, d)`` to
    ``(B, T P, w)``, ``proj`` (``PatchEmbed``'s ``Linear(d, w)`` of a patch
    of 1 x 1 of ``d`` channels: muP's input) plus ``sincos_3d(times, grid,
    w)``, optionally substituting masked positions with a learned
    ``mask_token`` before adding positions and an optional token-wise ``norm``
    (e.g. ``RMSNorm`` for ``norm='peri'``)."""

    def __init__(
        self,
        *,
        dim_in: int,
        times: int,
        grid: int,
        dim: int,
        norm: nn.Module | None = None,
        mask_token: bool = False,
    ) -> None:
        super().__init__(channels=dim_in, patch=1, size=grid, dim=dim)
        self.pos = sincos_3d(times, grid, dim)
        self.norm = norm
        self.mask_token: nn.Parameter | None = (
            nn.Parameter(torch.empty(dim)) if mask_token else None
        )

    @override
    def forward(self, x: Tensor, hidden: Tensor | None = None) -> Tensor:
        if self.mask_token is not None and hidden is not None:
            # Zero masked input tokens before proj so NaNs in masked rows never poison grads.
            x_vis = torch.where(hidden[..., None], 0.0, x)
            proj_vis = self.proj(x_vis)
            tok = torch.where(
                hidden[..., None], self.mask_token.to(proj_vis.dtype), proj_vis
            )
        else:
            tok = self.proj(x)
        y = tok + self.pos.to(tok.dtype)
        return _apply_norm(self.norm, y)


def has_enc_mask_token(encoder: nn.Module) -> bool:
    """Whether ``encoder`` replaces masked inputs with a learnable ``MuEmbed.mask_token``."""
    if not isinstance(encoder, (TokenEncoder, PAEncoder)):
        return False
    embed = encoder.vit[0].embed
    return isinstance(embed, MuEmbed) and embed.mask_token is not None


class PANormBlock(nn.Module):
    r"""Transformer block supporting principled normalization modes ``NORMS``:

    - ``"pre"``: standard Pre-LN ($y = x + \mathrm{Attn}(\mathrm{LN}(x))$,
      $x' = y + \mathrm{MLP}(\mathrm{LN}(y))$).
    - ``"peri"``: Peri-LN (Kim et al., ICML 2025):
      $y = x + \mathrm{RMS}(\mathrm{Attn}(\mathrm{RMS}(x)))$,
      $x' = y + \mathrm{RMS}(\mathrm{MLP}(\mathrm{RMS}(y)))$.
    - ``"hybrid"``: HybridNorm (Zhuo et al., NeurIPS 2025): QKV-RMSNorm inside
      attention with no pre-norm, $y = x + \mathrm{MHA}_{\mathrm{QKV}}(x)$,
      and Post-RMSNorm after FFN: $x' = \mathrm{RMS}(y + \mathrm{MLP}(y))$.
    - ``"pre-qk"``: Pre-RMSNorm + QK-RMSNorm (unnormalized $V$),
      $y = x + \mathrm{Attn}_{\mathrm{QK}}(\mathrm{RMS}(x))$,
      $x' = y + \mathrm{MLP}(\mathrm{RMS}(y))$.

    All ``RMSNorm`` layers use $\varepsilon =$ ``RMS_EPS``. Optional
    ``ls1`` / ``ls2`` LayerScale parameters are supported if registered.
    """

    def __init__(self, dim: int, heads: int, *, norm: str) -> None:
        super().__init__()
        if norm not in NORMS:
            raise ValueError(f"norm is one of {list(NORMS)}, not {norm!r}")
        if dim < 1 or heads < 1 or dim % heads != 0:
            raise ValueError(f"dim {dim} is not a positive multiple of heads {heads}")
        head_dim = dim // heads
        self._heads = heads
        self._norm = norm
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.fc1 = nn.Linear(dim, MLP_RATIO * dim)
        self.fc2 = nn.Linear(MLP_RATIO * dim, dim)
        self.norm1: nn.Module | None = None
        self.post1: nn.Module | None = None
        self.q_norm: nn.Module | None = None
        self.k_norm: nn.Module | None = None
        self.v_norm: nn.Module | None = None
        self.norm2: nn.Module | None = None
        self.post2: nn.Module | None = None
        self.ffn_norm: nn.Module | None = None
        if norm == "pre":
            self.norm1 = nn.LayerNorm(dim)
            self.norm2 = nn.LayerNorm(dim)
        elif norm == "peri":
            self.norm1 = nn.RMSNorm(dim, eps=RMS_EPS)
            self.post1 = nn.RMSNorm(dim, eps=RMS_EPS)
            self.norm2 = nn.RMSNorm(dim, eps=RMS_EPS)
            self.post2 = nn.RMSNorm(dim, eps=RMS_EPS)
        elif norm == "hybrid":
            self.q_norm = nn.RMSNorm(head_dim, eps=RMS_EPS)
            self.k_norm = nn.RMSNorm(head_dim, eps=RMS_EPS)
            self.v_norm = nn.RMSNorm(head_dim, eps=RMS_EPS)
            self.ffn_norm = nn.RMSNorm(dim, eps=RMS_EPS)
        else:  # "pre-qk"
            self.norm1 = nn.RMSNorm(dim, eps=RMS_EPS)
            self.q_norm = nn.RMSNorm(head_dim, eps=RMS_EPS)
            self.k_norm = nn.RMSNorm(head_dim, eps=RMS_EPS)
            self.norm2 = nn.RMSNorm(dim, eps=RMS_EPS)

    def forward_masked(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        """Apply the block to ``x`` ``(B, L, dim)`` with optional boolean
        ``attn_mask`` ``(B or 1, 1, L or 1, L)`` -> ``(B, L, dim)``."""
        n, length, d = x.shape
        h1 = _apply_norm(self.norm1, x)
        q, k, v = (
            self.qkv(h1)
            .reshape(n, length, 3, self._heads, d // self._heads)
            .permute(2, 0, 3, 1, 4)
        )  # each (n, heads, L, d_head)
        q = _apply_norm(self.q_norm, q)
        k = _apply_norm(self.k_norm, k)
        v = _apply_norm(self.v_norm, v)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = _apply_norm(
            self.post1, self.proj(a.transpose(1, 2).reshape(n, length, d))
        )
        ls1 = getattr(self, "ls1", None)
        x = x + (attn_out * ls1 if ls1 is not None else attn_out)
        h2 = _apply_norm(self.norm2, x)
        mlp_out = _apply_norm(self.post2, self.fc2(F.gelu(self.fc1(h2))))
        ls2 = getattr(self, "ls2", None)
        x = x + (mlp_out * ls2 if ls2 is not None else mlp_out)
        return _apply_norm(self.ffn_norm, x)

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.forward_masked(x)


class PAViTPart(nn.Module):
    """One stage of ``PAEncoder``: optional ``embed``, ``blocks``, and
    optional final ``norm`` (``head`` is always ``None``)."""

    def __init__(
        self,
        blocks: Sequence[nn.Module],
        *,
        embed: PatchEmbed | None = None,
        norm: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.embed = embed
        self.blocks = nn.ModuleList(blocks)
        self.norm = norm
        self.head: nn.Linear | None = None

    @override
    def forward(self, x: Tensor) -> Tensor:
        if self.embed is not None:
            x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return x if self.norm is None else self.norm(x)


class PAEncoder(nn.Module):
    """PA encoder mirroring ``TokenEncoder`` for arbitrary normalization blocks
    and block counts: ``tokens`` ``(B, |Ω|, d)`` (or visible subset via
    ``keep`` ``(B, V)``) -> ``(B, |Ω| or V, enc_width)``."""

    def __init__(
        self,
        parts: Sequence[PAViTPart],
        *,
        checkpoint_blocks: bool = False,
    ) -> None:
        super().__init__()
        self.parts = nn.ModuleList(parts)
        self._vit = list(parts)
        self._checkpoint = checkpoint_blocks

    @property
    def vit(self) -> list[PAViTPart]:
        """The ``PAViTPart`` stages, in order (same modules as ``parts``)."""
        return self._vit

    @override
    def forward(self, tokens: Tensor, keep: Tensor | None = None) -> Tensor:
        embed, norm = self._vit[0].embed, self._vit[-1].norm
        assert embed is not None
        x = embed(tokens)
        if keep is not None:
            x = take(x, keep)
        again = self._checkpoint and torch.is_grad_enabled()
        for part in self._vit:
            for block in part.blocks:
                x = checkpoint(block, x, use_reentrant=False) if again else block(x)
        return x if norm is None else norm(x)


class LinearKoopmanPredictor(nn.Module):
    r"""Token-local, strictly affine-in-$h$ future predictor conditioned on
    log-horizon $\tau = \log_2(\Delta t)$:

    $$\hat y_{j, p} = W\big((1 + \delta g(\tau)) \odot h_{i, p}\big) + b(\tau).$$

    For any fixed horizon $\tau$, $\hat y$ is strictly affine in $h_{i, p}$ with
    zero cross-token mixing and zero nonlinearity in $h$, forcing all spatial
    context and nonlinear motion extrapolation to live linearly in $h$.
    """

    def __init__(self, width_in: int, out_dim: int = TOKEN_DIM) -> None:
        super().__init__()
        self.width_in = width_in
        self.out_dim = out_dim
        self.out = nn.Linear(width_in, out_dim)
        self.vis_out = nn.Linear(width_in, out_dim)
        self.tau_mlp = nn.Sequential(
            nn.Linear(64, 128), nn.GELU(), nn.Linear(128, width_in + out_dim)
        )
        std = 1 / math.sqrt(width_in)
        for lin in (self.out, self.vis_out):
            nn.init.trunc_normal_(lin.weight, std=std, a=-2 * std, b=2 * std)
            nn.init.zeros_(lin.bias)
        last = self.tau_mlp[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def predict(self, h: Tensor, tau: Tensor) -> Tensor:
        """Predict future tokens ``(B, P, out_dim)`` from ``h`` ``(B, P, w)``
        at scalar per-sample log-horizon ``tau`` ``(B,)``."""
        emb = sincos_1d(tau.double(), 64).to(dtype=h.dtype, device=h.device)
        gb = self.tau_mlp(emb)  # (B, w + d)
        dg, bias = gb.split([self.width_in, self.out_dim], dim=-1)
        return self.out(h * (1.0 + dg[:, None, :])) + bias[:, None, :]

    def reconstruct(self, h: Tensor) -> Tensor:
        """Linear current-token readout ``(B, ..., out_dim)`` from ``h``."""
        return self.vis_out(h)


def resolve_conf(conf: RunConf, enc_width: int | None) -> RunConf:
    """Return ``conf`` with ``model.width`` overridden by ``enc_width`` (and
    validated head count) when ``enc_width`` is given."""
    if enc_width is None:
        return conf
    if enc_width < 1:
        raise ValueError(f"enc_width must be >= 1, got {enc_width}")
    if enc_width == conf.model.width:
        return conf
    heads = conf.model.heads
    if heads is None or conf.model.param == "mup":
        if enc_width % HEAD_DIM != 0:
            raise ValueError(f"enc_width {enc_width} must be a multiple of {HEAD_DIM}")
        heads = None
    elif enc_width % heads != 0:
        raise ValueError(f"enc_width {enc_width} is not a multiple of heads {heads}")
    return replace(conf, model=replace(conf.model, width=enc_width, heads=heads))


def _init_pa_parts(
    blocks: Sequence[PANormBlock],
    *,
    norm: str,
    total_blocks: int,
    param: str,
    width: int,
) -> None:
    r"""Initialize ``PANormBlock`` weights in order: M17 truncated normal
    (``INIT_STD``), optional muP $k^{-1/2}$ width scaling, and GPT-2
    $1/\sqrt{2L}$ depth scaling on residual projections (``proj``, ``fc2``)
    when ``norm == 'pre-qk'``."""
    k = width / BASE_WIDTH
    mup_scale = k**-0.5 if param == "mup" and k != 1.0 else 1.0
    depth_scale = 1.0 / math.sqrt(2 * total_blocks) if norm == "pre-qk" else 1.0
    with torch.no_grad():
        for block in blocks:
            for mod in block.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.trunc_normal_(
                        mod.weight, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD
                    )
                    nn.init.zeros_(mod.bias)
                    if mup_scale != 1.0:
                        mod.weight.mul_(mup_scale)
                    if depth_scale != 1.0 and mod in (block.proj, block.fc2):
                        mod.weight.mul_(depth_scale)
                elif isinstance(mod, nn.LayerNorm):
                    nn.init.ones_(mod.weight)
                    nn.init.zeros_(mod.bias)
                elif isinstance(mod, nn.RMSNorm):
                    nn.init.ones_(mod.weight)


def _init_pa_predictor(pred: Predictor) -> None:
    """Match ``jepa._init_predictor`` for ``Predictor`` built alongside
    ``PAEncoder``."""
    lecun = {id(pred.embed), id(pred.out)}
    for mod in pred.modules():
        if isinstance(mod, nn.Linear):
            std = 1 / math.sqrt(mod.in_features) if id(mod) in lecun else INIT_STD
            nn.init.trunc_normal_(mod.weight, std=std, a=-2 * std, b=2 * std)
            nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.LayerNorm):
            nn.init.ones_(mod.weight)
            nn.init.zeros_(mod.bias)
    nn.init.trunc_normal_(
        pred.mask_token, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD
    )


def build(
    conf: RunConf,
    *,
    seed: int,
    pred_width: int = PRED_WIDTH,
    pred_blocks: int = PRED_BLOCKS,
    layer_scale: float | None = None,
    linear_pred: bool = False,
    norm: str = "pre",
    enc_width: int | None = None,
    enc_blocks: int | None = None,
    enc_mask_token: bool = False,
) -> JEPAModules:
    """PA of ``conf`` (the anchor's config) on ``conf.device``: with
    ``norm='pre'`` and default block count ``4 * conf.model.blocks``, wraps
    ``build_jepa`` of ``seed`` (exact v1 backward compatibility); otherwise
    builds ``PAEncoder`` with ``PANormBlock`` of ``norm`` (``NORMS``), width
    ``enc_width``, and ``enc_blocks`` total blocks. The encoder's embedding is
    ``MuEmbed`` drawn from ``seed + fnd_jepa.EMBED_SEED``. With ``layer_scale``
    set, each encoder block gets learnable per-channel LayerScale parameters
    ``ls1`` / ``ls2`` initialized to ``layer_scale``. With ``linear_pred``, the
    predictor is replaced by ``LinearKoopmanPredictor``.

    Raises:
        ValueError: ``norm`` is not of ``NORMS``, ``enc_width < 1``,
            ``enc_blocks < 1``, or ``model.arch != 'vit'``.
    """
    if norm not in NORMS:
        raise ValueError(f"norm is one of {list(NORMS)}, not {norm!r}")
    if enc_blocks is not None and enc_blocks < 1:
        raise ValueError(f"enc_blocks must be >= 1, got {enc_blocks}")
    eff = resolve_conf(conf, enc_width)
    m, t = eff.model, eff.data.tours
    if m.arch != "vit":
        raise ValueError(f"the PA's encoder is the ViT, not {m.arch!r}")
    times, grid = t.frames // fnd_jepa.TUBELET, t.size // m.patch
    total_blocks = 4 * m.blocks if enc_blocks is None else enc_blocks
    dev = torch.device(eff.device)
    embed_norm = nn.RMSNorm(m.width, eps=RMS_EPS) if norm == "peri" else None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + fnd_jepa.EMBED_SEED)
        embed = MuEmbed(
            dim_in=TOKEN_DIM,
            times=times,
            grid=grid,
            dim=m.width,
            norm=embed_norm,
            mask_token=enc_mask_token,
        )
        std = 1 / math.sqrt(TOKEN_DIM)
        nn.init.trunc_normal_(embed.proj.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(embed.proj.bias)
        if embed.mask_token is not None:
            nn.init.trunc_normal_(
                embed.mask_token, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD
            )
    if norm == "pre" and total_blocks == 4 * m.blocks:
        mods = build_jepa(eff, seed=seed, token_dim=TOKEN_DIM, proj="fixed",
                          pred_width=pred_width, pred_blocks=pred_blocks)  # fmt: skip
        enc_mod = mods.encoder
        assert isinstance(enc_mod, TokenEncoder)  # build_jepa's
        enc_mod.vit[0].embed = embed.to(dev)
        encoder: TokenEncoder | PAEncoder = enc_mod
    else:
        with torch.random.fork_rng(devices=[]):
            blocks = [
                PANormBlock(m.width, m.head_count, norm=norm)
                for _ in range(total_blocks)
            ]
            # Re-seed before weight init so block 0's draws do not depend on total_blocks.
            torch.manual_seed(seed)
            _init_pa_parts(
                blocks,
                norm=norm,
                total_blocks=total_blocks,
                param=m.param,
                width=m.width,
            )
            out_norm: nn.Module = (
                nn.LayerNorm(m.width)
                if norm == "pre"
                else nn.Identity()
                if norm == "hybrid"
                else nn.RMSNorm(m.width, eps=RMS_EPS)
            )
            encoder = PAEncoder([PAViTPart(blocks, embed=embed, norm=out_norm)]).to(dev)
            projection = FixedProj(gaussian_projection(TOKEN_DIM, m.width, R_SEED))
            torch.manual_seed(seed + PREDICTOR_SEED)
            predictor = Predictor(
                width_in=m.width,
                grid=grid,
                dim=pred_width,
                depth=pred_blocks,
                out_dim=TOKEN_DIM,
            )
            _init_pa_predictor(predictor)
        if m.param == "mup":
            k = m.width / BASE_WIDTH
            with torch.no_grad():
                predictor.embed.weight.mul_(k**-0.5)
        mods = JEPAModules(encoder, projection.to(dev), predictor.to(dev))
    if layer_scale is not None:
        for part in encoder.vit:
            for block in part.blocks:
                block.register_parameter(
                    "ls1", nn.Parameter(torch.full((m.width,), layer_scale, device=dev))
                )
                block.register_parameter(
                    "ls2", nn.Parameter(torch.full((m.width,), layer_scale, device=dev))
                )
    if linear_pred:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + fnd_jepa.EMBED_SEED + 1)
            mods.predictor = LinearKoopmanPredictor(m.width, TOKEN_DIM).to(dev)
    return mods


def _attend_pa(
    block: Block | PANormBlock, x: Tensor, heads: int, attn_mask: Tensor | None = None
) -> Tensor:
    """``block``'s computation with optional general ``attn_mask`` and
    optional LayerScale parameters ``ls1`` / ``ls2``."""
    if isinstance(block, PANormBlock):
        return block.forward_masked(x, attn_mask)
    n, length, d = x.shape
    q, k, v = (
        block.qkv(block.norm1(x))
        .reshape(n, length, 3, heads, d // heads)
        .permute(2, 0, 3, 1, 4)
    )  # each (n, heads, L, d_head)
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    attn_out = block.proj(a.transpose(1, 2).reshape(n, length, d))
    ls1 = getattr(block, "ls1", None)
    x = x + (attn_out * ls1 if ls1 is not None else attn_out)
    mlp_out = block.fc2(F.gelu(block.fc1(block.norm2(x))))
    ls2 = getattr(block, "ls2", None)
    return x + (mlp_out * ls2 if ls2 is not None else mlp_out)


def encode_encoder(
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
    """Forward pass of ``encoder`` (``TokenEncoder`` or ``PAEncoder``) on
    ``tokens`` ``(B, |Ω|, 32)`` with optional ``keep`` ``(B, V)`` long,
    ``valid`` ``(B, V)`` bool, and ``hidden`` ``(B, |Ω|)`` bool (used when
    ``has_enc_mask_token(encoder)``) -> ``(B, |Ω| or V, enc_width)``."""
    parts = encoder.vit
    embed, norm = parts[0].embed, parts[-1].norm
    assert embed is not None
    if hidden is not None and has_enc_mask_token(encoder):
        if keep is not None:
            raise ValueError(
                "keep must be None when hidden is passed to enc_mask_token encoder"
            )
        assert isinstance(embed, MuEmbed)
        x = embed(tokens, hidden)
    else:
        x = embed(tokens)
    total = x.shape[1]
    if keep is not None:
        x = take(x, keep)
    attn_mask: Tensor | None
    if causal:
        per_t = total // times
        if keep is None:
            pos = torch.arange(total, device=x.device)[None]  # (1, |Ω|)
        else:
            pos = keep
        tok_t = pos // per_t  # (1 or B, L)
        c_mask = tok_t[:, :, None] >= tok_t[:, None, :]  # (1 or B, L, L)
        if valid is not None:
            m = c_mask[:, None, :, :] & valid[:, None, None, :]
            # Guard padded query rows (discarded by slot) against all-False softmax.
            attn_mask = m | (~valid[:, None, :, None])
        else:
            attn_mask = c_mask[:, None, :, :]
    else:
        attn_mask = None if valid is None else valid[:, None, None, :]
    again = again and torch.is_grad_enabled()
    for part in parts:
        for block in part.blocks:
            assert isinstance(block, (Block, PANormBlock))
            if again:
                x = checkpoint(
                    _attend_pa, block, x, heads, attn_mask, use_reentrant=False
                )
            else:
                x = _attend_pa(block, x, heads, attn_mask)
    return norm(x) if (final_ln and norm is not None) else x


def encode_pa(
    mods: JEPAModules,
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
    """PA encoder forward pass matching ``fnd_jepa.encode`` when ``causal=False``,
    ``final_ln=True``, and no LayerScale is attached; adding causal temporal
    masking ($t_q \\ge t_k$) when ``causal=True``, substituting masked positions
    when ``has_enc_mask_token(mods.encoder)``, and omitting the final token-wise
    norm when ``final_ln=False``."""
    encoder = mods.encoder
    assert isinstance(encoder, (TokenEncoder, PAEncoder))
    return encode_encoder(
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


def _complete_pa(
    mods: JEPAModules,
    context: Tensor,
    slot: Tensor | None,
    hidden: Tensor,
    times: int,
    ell: Tensor | None = None,
    *,
    enc_mask_token: bool = False,
) -> Tensor:
    """PA's completion head matching ``fnd_jepa.complete`` with explicit dtype
    casts for bf16 autocast and direct zeroed context support when
    ``enc_mask_token=True``."""
    pred = mods.predictor
    assert isinstance(pred, Predictor)
    dim = pred.mask_token.shape[0]
    grid = math.isqrt(hidden.shape[1] // times)
    if ell is None:
        table = sincos_3d(times, grid, dim).to(context)
    else:
        table = pred.st_positions(times, ell).to(context)
    if enc_mask_token:
        c = pred.embed(torch.where(hidden[..., None], 0.0, context))
    else:
        assert slot is not None
        c = pred.embed(take(context, slot))
    x = torch.where(hidden[..., None], pred.mask_token.to(c.dtype), c) + table.to(
        c.dtype
    )
    for block in pred.blocks:
        assert isinstance(block, Block)
        x = attend(block, x, dim // HEAD_DIM)
    return pred.out(pred.norm(x))


def pa_terms(
    mods: JEPAModules,
    x: Tensor,
    y: Tensor,
    hidden: Tensor,
    *,
    heads: int,
    times: int,
    ell: Tensor | None = None,
    vis_weight: float = 0.0,
    causal: bool = False,
    final_ln: bool = True,
    y_fut: Tensor | None = None,
    pred_mask: Tensor | None = None,
    again: bool = False,
    precision: str = "fp32",
) -> dict[str, Tensor]:
    r"""PA's loss (module docstring) of the input tokens ``x`` ``(B, |Ω|,
    d)`` and their targets ``y`` (the same of a run) under the masks
    ``hidden`` ``(B, |Ω|)`` (True hidden): ``loss``; detached, each stack's
    error ``per`` ``(B,)`` and the predictions ``predictions`` ``(B, |Ω|,
    d)`` (read at the hidden tokens).

    When ``mods.predictor`` is ``LinearKoopmanPredictor``:
    - With ``y_fut`` ``(B, P, d)`` (arm ``Ls``): the encoder runs over the full
      dense 0.8 s stack (zero train-test shift) and ``h[:, -1]`` predicts the
      future lookahead tubelet ``y_fut`` linearly at log-lag ``ell``.
    - Without ``y_fut`` (arms ``D1``/``Ds``): the encoder runs causally over all
      tokens and predicts every causal future pair $(i < j)$ linearly.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision is one of {list(PRECISIONS)}, not {precision!r}")
    out_dtype = y.dtype
    ctx = _autocast(x.device, precision)
    if isinstance(mods.predictor, LinearKoopmanPredictor):
        pred = mods.predictor
        if y_fut is not None:
            with ctx:
                h = encode_pa(
                    mods, x, heads, times=times, causal=causal, final_ln=final_ln,
                    again=again,
                )  # fmt: skip
                b, total, _ = h.shape
                per_t = total // times
                h4 = h.reshape(b, times, per_t, -1)
                y4 = y.reshape(b, times, per_t, -1)
                h_last = h4[:, -1]  # (B, P, w)
                tau = (
                    torch.zeros(b, device=x.device, dtype=torch.float64)
                    if ell is None
                    else ell.double()
                )
                y_hat = pred.predict(h_last, tau).to(out_dtype)  # (B, P, 32)
            per = (y_hat - y_fut).square().mean((-2, -1))  # (B,)
            loss = per.mean()
            if vis_weight > 0.0:
                with ctx:
                    vis_hat = pred.reconstruct(h_last).to(out_dtype)
                vis_err = (vis_hat - y4[:, -1]).square().mean((-2, -1))
                loss = loss + vis_weight * vis_err.mean()
            return {"loss": loss, "per": per.detach(), "predictions": y_hat.detach()}
        with ctx:
            h = encode_pa(
                mods, x, heads, times=times, causal=True, final_ln=final_ln, again=again
            )
        b, total, _ = h.shape
        per_t = total // times
        h4 = h.reshape(b, times, per_t, -1)
        y4 = y.reshape(b, times, per_t, -1)
        base_ell = (
            torch.zeros(b, device=x.device, dtype=torch.float64)
            if ell is None
            else ell.double()
        )
        pair_losses: list[Tensor] = []
        preds = torch.zeros_like(y4)
        for i in range(times - 1):
            for j in range(i + 1, times):
                tau = base_ell + math.log2(j - i)
                with ctx:
                    y_hat = pred.predict(h4[:, i], tau).to(out_dtype)  # (B, P, 32)
                pair_losses.append((y_hat - y4[:, j]).square().mean((-2, -1)))
                if j == i + 1:
                    preds[:, j] = y_hat.detach()
        per = torch.stack(pair_losses, dim=0).mean(0)  # (B,)
        loss = per.mean()
        if vis_weight > 0.0:
            with ctx:
                vis_hat = pred.reconstruct(h).to(out_dtype)
            vis_err = (vis_hat - y).square().mean((-2, -1))
            loss = loss + vis_weight * vis_err.mean()
        return {
            "loss": loss,
            "per": per.detach(),
            "predictions": preds.reshape(b, total, -1),
        }
    score_mask = hidden if pred_mask is None else pred_mask
    assert isinstance(mods.encoder, (TokenEncoder, PAEncoder))
    enc_mt = has_enc_mask_token(mods.encoder)
    if enc_mt:
        with ctx:
            context = encode_pa(
                mods, x, heads, times=times, causal=causal, final_ln=final_ln,
                again=again, hidden=hidden,
            )  # fmt: skip
            y_hat = _complete_pa(
                mods, context, None, hidden, times, ell, enc_mask_token=True
            ).to(out_dtype)
    else:
        keep, valid, slot = context_index(hidden)
        with ctx:
            context = encode_pa(
                mods, x, heads, keep, valid, times=times, causal=causal,
                final_ln=final_ln, again=again,
            )  # fmt: skip
            y_hat = _complete_pa(mods, context, slot, hidden, times, ell).to(out_dtype)
    err = (y_hat - y).square().mean(-1)  # (B, |Ω|)
    per = (err * score_mask).sum(1) / score_mask.sum(1)
    loss = per.mean()
    if vis_weight > 0.0:
        vis = ~score_mask
        has_vis = vis.any(1)
        if bool(has_vis.any()):
            vis_per = (err * vis).sum(1) / vis.sum(1).clamp(min=1)
            loss = loss + vis_weight * vis_per[has_vis].mean()
    return {"loss": loss, "per": per.detach(), "predictions": y_hat.detach()}


def joint_terms(
    vae: TubeletVAE,
    mods: JEPAModules,
    x: Tensor,
    u: Tensor,
    eps: Tensor,
    hidden: Tensor,
    *,
    heads: int,
    times: int,
    ell: Tensor | None = None,
    vis_weight: float = 0.0,
    pullback: bool = False,
    causal: bool = False,
    final_ln: bool = True,
    x_fut: Tensor | None = None,
    x_target: Tensor | None = None,
    pred_mask: Tensor | None = None,
    again: bool = False,
    beta: float = 1.0,
    precision: str = "fp32",
) -> dict[str, Tensor]:
    r"""One step's loss (module docstring) of the stacks ``x`` u8 ``(B, 8, 3,
    S, S)`` with the dequantization ``u`` (as ``x``) and the VAE's noise
    ``eps`` ``(B, T, G, G, C)`` under the masks ``hidden`` ``(B, |Ω|)``:
    ``loss`` $= -\mathcal{L}_\beta / D + L_{\mathrm{PA}}$, its terms ``elbo``
    ($-\mathcal{L}_\beta / D$) and ``pa``; of ``tok_vae.neg_elbo`` ``nll``,
    ``kl``, ``sq`` and ``kl_channels`` (a stack, or summed); detached,
    $\mu$ ``mu`` ``(B, T, G, G, C)`` and merged, PA's ``tokens`` ``(B, |Ω|,
    32)`` (and ``tokens_target`` when ``x_target`` is given, computed under
    ``torch.no_grad()`` so no gradient enters the VAE); of ``pa_terms`` ``per``
    and ``predictions`` (``again`` its)."""
    amp_bf16 = precision == "bf16"
    dt = vae.log_sigma.dtype
    ctx = _autocast(x.device, precision)
    v = tok_vae.neg_elbo(vae, x, u, eps, beta=beta, amp_bf16=amp_bf16)
    mu = v["mu"].detach()
    w = pullback_scale(vae) if pullback else None
    y = tok_vae.merge(mu * w if w is not None else mu)
    y_fut: Tensor | None = None
    if x_fut is not None:
        with torch.no_grad():
            with ctx:
                mu_fut = vae.posterior(x_fut)[0].detach().to(dt)
            y_fut = tok_vae.merge(mu_fut * w if w is not None else mu_fut)
    y_target: Tensor | None = None
    if x_target is not None:
        with torch.no_grad():
            with ctx:
                mu_t = vae.posterior(x_target)[0].detach().to(dt)
            y_target = tok_vae.merge(mu_t * w if w is not None else mu_t)
    p = pa_terms(
        mods, y, y if y_target is None else y_target, hidden, heads=heads,
        times=times, ell=ell, vis_weight=vis_weight, causal=causal,
        final_ln=final_ln, y_fut=y_fut, pred_mask=pred_mask, again=again,
        precision=precision,
    )  # fmt: skip
    elbo = v["loss"] / x[0].numel()
    out = {"loss": elbo + p["loss"], "elbo": elbo, "pa": p["loss"],
           "nll": v["nll"], "kl": v["kl"], "sq": v["sq"],
           "kl_channels": v["kl_channels"], "mu": mu, "tokens": y,
           "per": p["per"], "predictions": p["predictions"]}  # fmt: skip
    if y_fut is not None:
        out["y_fut"] = y_fut
    if y_target is not None:
        out["tokens_target"] = y_target
    return out


_STEP_KEYS = ("loss", "elbo", "pa", "nll", "kl", "sq")


def joint_backward(
    vae: TubeletVAE,
    mods: JEPAModules,
    x: Tensor,
    u: Tensor,
    eps: Tensor,
    hidden: Tensor,
    *,
    heads: int,
    times: int,
    ell: Tensor | None = None,
    vis_weight: float = 0.0,
    pullback: bool = False,
    causal: bool = False,
    final_ln: bool = True,
    x_fut: Tensor | None = None,
    x_target: Tensor | None = None,
    pred_mask: Tensor | None = None,
    again: bool = False,
    micro_batch: int | None = None,
    beta: float = 1.0,
    precision: str = "fp32",
    terms_fn: Callable[..., dict[str, Tensor]] | None = None,
) -> dict[str, Tensor]:
    """Compute ``joint_terms`` (or ``terms_fn``) and call ``backward()``,
    accumulating gradients over ``micro_batch``-sized chunks when
    ``micro_batch`` < ``len(x)``.

    Because neither the VAE nor PA uses cross-sample normalization and every
    loss term is a mean over samples (reweighting the visible-token term by
    each chunk's share of rows with visible tokens), accumulating
    ``loss / chunks`` yields the same loss and gradients as a single full-batch
    step (up to floating point reduction order) with proportionally lower peak
    activation memory.

    Raises:
        ValueError: ``micro_batch`` is non-positive or does not divide
            ``len(x)``.
    """
    b = len(x)
    mb = b if micro_batch is None else micro_batch
    if mb <= 0 or b % mb != 0:
        raise ValueError(f"micro_batch must be a positive divisor of {b}, not {mb}")
    fn = joint_terms if terms_fn is None else terms_fn
    chunks = b // mb
    if chunks == 1:
        terms = fn(
            vae, mods, x, u, eps, hidden, heads=heads, times=times,
            ell=ell, vis_weight=vis_weight, pullback=pullback, causal=causal,
            final_ln=final_ln, x_fut=x_fut, x_target=x_target,
            pred_mask=pred_mask, again=again, beta=beta, precision=precision,
        )  # fmt: skip
        terms["loss"].backward()
        return {k: terms[k].detach() for k in _STEP_KEYS}
    totals = {
        k: torch.zeros((), dtype=torch.float64, device=x.device) for k in _STEP_KEYS
    }
    reweight_vis = vis_weight > 0.0 and not isinstance(
        mods.predictor, LinearKoopmanPredictor
    )
    score_mask = hidden if pred_mask is None else pred_mask
    total_vis = int((~score_mask).any(1).sum()) if reweight_vis else 0
    for i in range(0, b, mb):
        s = slice(i, i + mb)
        if reweight_vis:
            chunk_vis = int((~score_mask[s]).any(1).sum())
            eff_vis_weight = (
                vis_weight * (chunks * chunk_vis / total_vis) if total_vis > 0 else 0.0
            )
        else:
            eff_vis_weight = vis_weight
        terms = fn(
            vae, mods, x[s], u[s], eps[s], hidden[s], heads=heads, times=times,
            ell=None if ell is None else ell[s], vis_weight=eff_vis_weight,
            pullback=pullback, causal=causal, final_ln=final_ln,
            x_fut=None if x_fut is None else x_fut[s],
            x_target=None if x_target is None else x_target[s],
            pred_mask=None if pred_mask is None else pred_mask[s],
            again=again, beta=beta, precision=precision,
        )  # fmt: skip
        (terms["loss"] / chunks).backward()
        for k in _STEP_KEYS:
            totals[k] += terms[k].detach().double()
    out_dtype = vae.log_sigma.dtype
    return {k: (totals[k] / chunks).to(dtype=out_dtype) for k in _STEP_KEYS}


# -- the validation video -------------------------------------------------------


@dataclass(frozen=True)
class PAVal:
    """The validation video's 128 px stacks (module docstring): ``stacks`` u8
    ``(V, 8, 3, S, S)`` and their ``masks`` ``(V, |Ω|)``; ``held`` u8 ``(C,
    8, 3, S, S)``; ``video`` its name; optional ``future`` u8 ``(V, 2, 3, S,
    S)`` for lookahead arm ``Ls``; optional ``targets`` u8 ``(V, 8, 3, S, S)``,
    ``pred_masks`` ``(V, |Ω|)`` bool, and ``ell`` ``(V,)`` float64 for ``G2``."""

    video: str
    stacks: Tensor
    masks: Tensor
    held: Tensor
    future: Tensor | None = None
    targets: Tensor | None = None
    pred_masks: Tensor | None = None
    ell: Tensor | None = None


def pa_val(
    root: Path, data: RunConf, arm: str, *, times: int, grid: int,
    count: int, held: int, s_max: int = 1,
) -> PAVal:  # fmt: skip
    """The ``PAVal`` of the 128 px data at ``root`` (``data`` its config):
    the validation video and ``count`` stacks' last frames and masks drawn as
    ``fnd_val.val_set`` draws them (``fnd_val.VAL_SEED``; $s$ = 1, or up to
    ``s_max`` for ``arm == 'G2'``), ``held`` stacks whose last frames are
    spread evenly."""
    # fnd_val reads jepa_eval, which imports jepa_iid: imported here
    from exp.vision.fnd_val import VAL_SEED

    t = data.data.tours
    names = [v for v in videos(root) if v != t.held_out]
    video = split_videos(names, DynConf().split_seed)["val"][0]
    reader = U8Reader(root / video)
    span = (t.frames - 1) * t.stride
    back = torch.arange(t.frames - 1, -1, -1) * t.stride
    gen = torch.Generator().manual_seed(VAL_SEED)
    last = torch.linspace(span, len(reader) - 1, held).round().long()
    held_stacks = torch.stack([reader[e - back] for e in last])
    if arm == "G2":
        step_frames = t.frames * t.stride
        if s_max < 1:
            raise ValueError(f"G2 requires s_max >= 1, got {s_max}")
        if span + s_max * step_frames >= len(reader):
            raise ValueError(
                f"G2 s_max={s_max} fits in no validation video (len={len(reader)})"
            )
        _, deltas, ell, masks, pred_masks = draw_g2_masks(
            count, times, grid, s_max, gen
        )
        shifts = deltas * step_frames
        lo = span + (-shifts).clamp(min=0)
        hi = len(reader) - shifts.clamp(min=0)
        avail = hi - lo
        ends = lo + fnd_jepa.uniform_int(avail, gen)
        stacks = torch.stack([reader[e - back] for e in ends])
        targets = torch.stack(
            [
                stacks[i]
                if int(shifts[i]) == 0
                else reader[int(ends[i] + shifts[i]) - back]
                for i in range(count)
            ]
        )
        return PAVal(
            video,
            stacks,
            masks,
            held_stacks,
            None,
            targets=targets,
            pred_masks=pred_masks,
            ell=ell,
        )
    spacing = torch.ones(count, dtype=torch.long)
    lookahead_frames = 8 if arm == "Ls" else 0  # delta=4 tubelets = 0.8 s ahead
    ends = spacing * span + fnd_jepa.uniform_int(
        len(reader) - lookahead_frames - spacing * span, gen
    )
    future: Tensor | None = None
    if arm in ("E1", "Es"):
        masks = draw_extrap_masks(count, times, grid, gen)
    elif arm in ("F1", "Fs"):
        masks = draw_future_masks(count, times, grid, gen)
    elif arm in ("G", "Gs"):
        masks = draw_general_masks(count, times, grid, gen)
    elif arm in ("D1", "Ds"):
        # Dense causal 1-step-ahead eval mask: timesteps 1..times-1 are targets.
        m = torch.zeros(count, times, grid * grid, dtype=torch.bool)
        m[:, 1:] = True
        masks = m.reshape(count, -1)
    elif arm == "Ls":
        masks = torch.ones(count, grid * grid, dtype=torch.bool)
        fut_off = torch.tensor(
            [lookahead_frames - 1, lookahead_frames], dtype=torch.long
        )
        future = torch.stack([reader[e + fut_off] for e in ends])
    else:
        the = fnd_jepa.ARMS[arm]
        masks = fnd_jepa.draw_masks(count, times, grid, the.timed, gen)[0]
    return PAVal(
        video,
        torch.stack([reader[e - back] for e in ends]),
        masks,
        held_stacks,
        future,
    )


@torch.no_grad()
def val_rows(
    vae: TubeletVAE,
    mods: JEPAModules,
    val: PAVal,
    *,
    heads: int,
    times: int,
    scaled: bool = False,
    pullback: bool = False,
    causal: bool = False,
    final_ln: bool = True,
    beta: float = 1.0,
    precision: str = "fp32",
) -> dict[str, Any]:
    """The numbers of ``val`` (module docstring), ``fnd_jepa.EVAL_BATCH``
    stacks at a time."""
    dev = vae.log_sigma.device
    ctx = _autocast(dev, precision)
    gen = torch.Generator().manual_seed(VAE_VAL_SEED)
    c = vae.shape.channels
    sums = torch.zeros(4, dtype=torch.float64)
    kl_c = torch.zeros(c, dtype=torch.float64)
    per, sq, ys = [], [], []
    count = 0
    for i in range(0, len(val.stacks), fnd_jepa.EVAL_BATCH):
        s = slice(i, i + fnd_jepa.EVAL_BATCH)
        x = val.stacks[s].to(dev)
        hidden = val.masks[s].to(dev)
        x_fut = None if val.future is None else val.future[s].to(dev)
        x_target = None if val.targets is None else val.targets[s].to(dev)
        pred_mask = None if val.pred_masks is None else val.pred_masks[s].to(dev)
        g = x.shape[-1] // vae.shape.patch
        u = torch.rand(x.shape, generator=gen).to(dev)
        eps = torch.randn(len(x), x.shape[1] // TUBELET, g, g, c, generator=gen).to(dev)
        if val.ell is not None:
            ell: Tensor | None = val.ell[s].to(dev)
        elif x_fut is not None:
            ell = torch.full((len(x),), 2.0, device=dev)  # log2(4) = 0.8s
        else:
            ell = torch.zeros(len(x), device=dev) if scaled else None
        out = joint_terms(
            vae, mods, x, u, eps, hidden, heads=heads, times=times,
            ell=ell, pullback=pullback, causal=causal, final_ln=final_ln,
            x_fut=x_fut, x_target=x_target, pred_mask=pred_mask, beta=beta,
            precision=precision,
        )  # fmt: skip
        y = (
            out["tokens_target"]
            if x_target is not None
            else out["y_fut"]
            if x_fut is not None
            else out["tokens"]
        )
        score_mask = hidden if pred_mask is None else pred_mask
        n = len(x)
        with ctx:
            dec = vae.decode(out["mu"]).float()
        mse = (dec - (x.float() + 0.5) / 256).square().mean()
        nll_d, kl_d = out["nll"].double(), out["kl"].double()
        val_loss = (
            nll_d
            if beta == 0.0
            else (nll_d + kl_d if beta == 1.0 else nll_d + beta * kl_d)
        )
        row = [val_loss, nll_d, kl_d, mse.double()]
        sums += torch.stack([v.cpu() * n for v in row])
        kl_c += out["kl_channels"].double().cpu()
        count += n * (x.shape[1] // TUBELET) * g * g
        per.append(out["per"])
        ys.append(y.double())
        sq.append(((out["predictions"] - y).square().sum(-1) * score_mask).double())
    means = (sums / len(val.stacks)).tolist()
    kl_per = (kl_c / count).tolist()
    y_all = torch.cat(ys)  # (V, |Ω|, d)
    all_score_mask = (val.masks if val.pred_masks is None else val.pred_masks).to(dev)
    dev2 = (y_all - y_all.mean(0)).square().sum(-1) * all_score_mask
    pooled = []
    for chunk in val.held.split(fnd_jepa.EVAL_BATCH):
        with ctx:
            toks = _vae_tokens(vae, chunk.to(dev), pullback=pullback).to(
                vae.log_sigma.dtype
            )
            h = encode_pa(
                mods, toks, heads, times=times, causal=causal, final_ln=final_ln
            )
        pooled.append(h.mean(1).double())
    return {
        "val_loss": means[0],
        "val_nll": means[1],
        "val_kl": means[2],
        "val_mse": means[3],
        "kl_channels": kl_per,
        "used": sum(v > USED_KL for v in kl_per),
        "log_sigma": float(vae.log_sigma),
        "val_pred": float(torch.cat(per).mean()),
        "val_rel": float(torch.cat(sq).sum() / dev2.sum()),
        "y_var": float(y_all.flatten(1).var(0).mean()),
        "rank": float(effective_rank(torch.cat(pooled))),
    }


# -- a run ----------------------------------------------------------------------


def encoder_width(mods: JEPAModules, enc_width: int | None = None) -> int:
    """Return ``mods.encoder``'s actual output width, verifying ``enc_width``
    against it when given.

    Raises:
        ValueError: ``mods.encoder`` has no ``PatchEmbed`` or ``enc_width``
            disagrees with the encoder's actual width.
    """
    actual = next(
        (
            int(m.proj.out_features)
            for m in mods.encoder.modules()
            if isinstance(m, PatchEmbed)
        ),
        None,
    )
    if actual is None:
        raise ValueError("cannot infer encoder width: no PatchEmbed in mods.encoder")
    if enc_width is not None and enc_width != actual:
        raise ValueError(f"enc_width {enc_width} does not match encoder width {actual}")
    return actual


def mup_mults(mods: JEPAModules, width: int) -> dict[Tensor, float]:
    """muP learning rate multipliers for both standard ``Predictor`` and
    ``LinearKoopmanPredictor``."""
    if not isinstance(mods.predictor, LinearKoopmanPredictor):
        return jepa_mup_lr(mods, width)
    k_w = width / BASE_WIDTH
    embeds = [m for m in mods.encoder.modules() if isinstance(m, PatchEmbed)]
    inputs = {id(embeds[0].proj.weight)} if embeds else set()
    enc_mats = {
        id(m.weight)
        for m in mods.encoder.modules()
        if isinstance(m, nn.Linear) and id(m.weight) not in inputs
    }
    pred = mods.predictor
    out_mats = {id(pred.out.weight), id(pred.vis_out.weight)}
    mult: dict[Tensor, float] = {}
    for p in mods.parameters():
        if id(p) in enc_mats or id(p) in out_mats:
            mult[p] = k_w**-1
        else:
            mult[p] = 1.0
    return mult


def _optimizer(
    vae: TubeletVAE,
    mods: JEPAModules,
    conf: RunConf,
    lr: float,
    *,
    pa_lr: float | None = None,
    enc_width: int | None = None,
) -> torch.optim.AdamW:
    """One AdamW without weight decay of the VAE and PA, a group per
    ``(owner, mult)`` (muP's of PA, 1 of the VAE; ``pa_lr`` defaults to ``lr``)."""
    lr_pa = lr if pa_lr is None else pa_lr
    width = encoder_width(mods, enc_width)
    mult = mup_mults(mods, width) if conf.model.param == "mup" else {}
    by: dict[tuple[str, float], list[nn.Parameter]] = {}
    for p in vae.parameters():
        by.setdefault(("vae", 1.0), []).append(p)
    for p in mods.parameters():
        by.setdefault(("pa", mult.get(p, 1.0)), []).append(p)
    groups = [
        {
            "params": ps,
            "lr": (lr if own == "vae" else lr_pa) * m,
            "mult": m,
            "owner": own,
        }
        for (own, m), ps in by.items()
    ]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=0.0)


def _grad_norm(params: Sequence[nn.Parameter]) -> Tensor:
    return torch.nn.utils.clip_grad_norm_(params, math.inf)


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
    micro_batch: int | None = None,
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
    """Learn the VAE of ``shape`` and PA together (module docstring) on the
    128 px data ``hires_data`` at ``root`` into ``out``: ``config.yaml``
    (PA's, ``conf``), ``pa.json`` (these settings), ``train.jsonl`` (every
    ``log_every`` steps the means since the last row of ``loss``, ``elbo``,
    ``pa``, ``nll``, ``kl``, ``sq``, ``grad_vae``, ``grad_pa`` and
    ``hidden``; ``log_sigma``, ``lr``, ``sec``, ``draw_sec`` (the waits for
    the next batch)), ``val.jsonl``, ``recon/<step>.png`` and ``ckpt/<t>.pt``
    at the checkpoints. ``val_count`` and ``held_count`` (``fnd_val``'s if
    None) are the validation's stacks; ``checkpoint_blocks`` computes the
    encoder's blocks again in the backward (the same numbers, less memory).

    Raises:
        ValueError: ``arm`` is not of ``ARMS``, ``norm`` is not of ``NORMS``,
            ``beta`` is negative or not finite, or ``enc_width``/``enc_blocks``
            is invalid.
        FloatingPointError: A mean of ``train.jsonl`` is not finite.
    """
    # fnd_val reads jepa_eval, which imports jepa_iid: imported here
    from exp.vision.fnd_val import HELD_COUNT, VAL_COUNT

    if arm not in ARMS:
        raise ValueError(f"arm is one of {list(ARMS)}, not {arm!r}")
    if norm not in NORMS:
        raise ValueError(f"norm is one of {list(NORMS)}, not {norm!r}")
    if not (0.0 <= beta < math.inf):
        raise ValueError(f"beta must be finite and >= 0, got {beta!r}")
    if enc_blocks is not None and enc_blocks < 1:
        raise ValueError(f"enc_blocks must be >= 1, got {enc_blocks}")
    conf = resolve_conf(conf, enc_width)
    mb = batch if micro_batch is None else micro_batch
    if mb <= 0 or batch % mb != 0:
        raise ValueError(f"micro_batch must be a positive divisor of {batch}, not {mb}")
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
    val = pa_val(
        root,
        data,
        arm,
        times=times,
        grid=grid,
        count=VAL_COUNT if val_count is None else val_count,
        held=HELD_COUNT if held_count is None else held_count,
        s_max=s_max,
    )
    pics = val.held[torch.linspace(0, len(val.held) - 1, PICTURE_STACKS).round().long()]
    settings: dict[str, Any] = {
        "vae": {"shape": asdict(shape), "width": vae_width},
        "hires_data": hires_data,
        "size": SIZE,
        "arm": arm,
        "times": times,
        "grid": grid,
        "token_dim": TOKEN_DIM,
        "predictor": {"width": pred_width, "blocks": pred_blocks},
        "loss": "neg_elbo / D + pa (mu detached)",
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
        "micro_batch": mb,
        "warmup": warmup,
        "ckpt_steps": stamps,
        "optimizer": "adamw(betas=(0.9, 0.999), eps=1e-8, weight_decay=0), "
        "muP of PA, 1 of the VAE",
        "seeds": {
            "init": seed,
            "draw": seed + DRAW_SEED,
            "noise": seed + NOISE_SEED,
            "mask": seed + MASK_SEED,
            "vae_val": VAE_VAL_SEED,
        },  # fmt: skip
        "val": {"video": val.video, "count": len(val.stacks), "held": len(val.held)},
        "checkpoint_blocks": checkpoint_blocks,
        "determinism": configure_precision(conf.device, precision),
    }
    prov = of_diagnosis({})
    settings["provenance"] = {k: v for k, v in prov.items() if k != "settings"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(to_dict(conf), sort_keys=False))
    (out / "pa.json").write_text(json.dumps(settings, indent=1))
    vae = tok_vae.build(shape, seed=seed, device=conf.device, width=vae_width)
    mods = build(
        conf, seed=seed, pred_width=pred_width, pred_blocks=pred_blocks,
        layer_scale=layer_scale, linear_pred=linear_pred, norm=norm,
        enc_width=m.width, enc_blocks=total_blocks, enc_mask_token=enc_mask_token,
    )  # fmt: skip
    lr_pa = lr if pa_lr is None else pa_lr
    opt = _optimizer(vae, mods, conf, lr, pa_lr=lr_pa, enc_width=m.width)
    step_terms: Any = torch.compile(joint_terms) if compile_model else joint_terms
    vae_params, pa_params = list(vae.parameters()), mods.parameters()
    units = Units(data, root, "all", seed=seed + DRAW_SEED)
    mask_gen = torch.Generator().manual_seed(seed + MASK_SEED)
    spacing_gen = torch.Generator().manual_seed(seed + SPACING_SEED)
    noise = torch.Generator(device=dev).manual_seed(seed + NOISE_SEED)
    timed = (
        False
        if (extrap or future or general or g2 or linear_pred)
        else fnd_jepa.ARMS[arm].timed
    )
    g = SIZE // shape.patch
    dense_mask = torch.zeros(batch, times, grid * grid, dtype=torch.bool)
    dense_mask[:, 1:] = True
    dense_mask_flat = dense_mask.reshape(batch, -1)
    lookahead_mask = torch.ones(batch, grid * grid, dtype=torch.bool)

    def draw() -> tuple[
        Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None, Tensor | None
    ]:
        """The next batch: 128 px stacks, masks, log2(lag)/ell, x_fut, x_target,
        and pred_mask."""
        if g2:
            _, deltas, ell_g2, enc_hidden, pred_mask = draw_g2_masks(
                batch, times, grid, s_max, mask_gen
            )
            x, x_target = draw_stack_pairs(units, deltas)
            return x, enc_hidden, ell_g2, None, x_target, pred_mask
        if lookahead:
            lags = draw_lags(batch, 1, s_max, spacing_gen)
            x, x_fut = draw_lookahead(units, lags)
            return x, lookahead_mask, lags.double().log2(), x_fut, None, None
        if scaled:
            sp = draw_lags(batch, 1, s_max, spacing_gen)
            x = draw_tubelet_spaced(units, sp)
            ell: Tensor | None = sp.double().log2()
        else:
            x = units.draw(batch)
            ell = None
        if extrap:
            hidden = draw_extrap_masks(batch, times, grid, mask_gen)
        elif future:
            hidden = draw_future_masks(batch, times, grid, mask_gen)
        elif general:
            hidden = draw_general_masks(batch, times, grid, mask_gen)
        elif linear_pred:
            hidden = dense_mask_flat
        else:
            hidden = fnd_jepa.draw_masks(batch, times, grid, timed, mask_gen)[0]
        return x, hidden, ell, None, None, None

    start = time.monotonic()
    val_log = (out / "val.jsonl").open("w")
    (out / "recon").mkdir(exist_ok=True)

    def save(step: int) -> None:
        frame = step * batch
        ckpt.save_eval(out, program="pa", group="iid",
                       t=round(frame * conf.time.frame, 6), frame=frame,
                       modules={"vae": vae, **mods.modules()})  # fmt: skip
        row = val_rows(
            vae, mods, val, heads=heads, times=times, scaled=scaled,
            pullback=pullback, causal=causal_eff, final_ln=final_ln, beta=beta,
            precision=precision,
        )  # fmt: skip
        val_log.write(
            json.dumps({"step": step, **row, "sec": time.monotonic() - start}) + "\n"
        )
        val_log.flush()
        write_png(out / "recon" / f"{step:06d}.png", tok_vae.picture(vae, pics))

    keys = ("loss", "elbo", "pa", "nll", "kl", "sq", "grad_vae", "grad_pa", "hidden")
    acc = torch.zeros(len(keys), dtype=torch.float64, device=dev)
    n, wait = 0, 0.0
    log = (out / "train.jsonl").open("w")
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(draw)
        for step in range(steps):
            if step in stamps:
                save(step)
            t0 = time.monotonic()
            x, hidden, ell, x_fut, x_target, pred_mask = nxt.result()
            wait += time.monotonic() - t0
            nxt = pool.submit(draw)
            x, hidden = x.to(dev, non_blocking=True), hidden.to(dev)
            ell_dev = None if ell is None else ell.to(dev)
            x_fut_dev = None if x_fut is None else x_fut.to(dev, non_blocking=True)
            x_target_dev = (
                None if x_target is None else x_target.to(dev, non_blocking=True)
            )
            pred_mask_dev = None if pred_mask is None else pred_mask.to(dev)
            u = torch.rand(x.shape, generator=noise, device=dev)
            eps = torch.randn(len(x), x.shape[1] // TUBELET, g, g, shape.channels,
                              generator=noise, device=dev)  # fmt: skip
            rate = lr_at(step, lr=lr, warmup=warmup, steps=steps)
            rate_pa = lr_at(step, lr=lr_pa, warmup=warmup, steps=steps)
            for group in opt.param_groups:
                base = rate if group["owner"] == "vae" else rate_pa
                group["lr"] = base * group["mult"]
            opt.zero_grad(set_to_none=True)
            terms = joint_backward(
                vae, mods, x, u, eps, hidden, heads=heads, times=times,
                ell=ell_dev, vis_weight=vis_weight, pullback=pullback,
                causal=causal_eff, final_ln=final_ln, x_fut=x_fut_dev,
                x_target=x_target_dev, pred_mask=pred_mask_dev,
                again=checkpoint_blocks, micro_batch=mb, beta=beta,
                precision=precision, terms_fn=step_terms,
            )  # fmt: skip
            norms = [_grad_norm(vae_params), _grad_norm(pa_params)]
            opt.step()
            row = [terms[k] for k in keys[:6]]
            acc += torch.stack([*row, *norms, hidden.float().mean()]).double()
            n += 1
            if (step + 1) % log_every == 0 or step + 1 == steps:
                means = (acc / n).tolist()
                if not all(map(math.isfinite, means)):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                rec = {"step": step + 1, **dict(zip(keys, means, strict=True))}
                rec |= {"log_sigma": float(vae.log_sigma.detach()), "lr": rate,
                        "sec": time.monotonic() - start, "draw_sec": wait}  # fmt: skip
                if dev.type == "cuda":
                    rec["max_mem"] = torch.cuda.max_memory_allocated(dev) / 2**30
                log.write(json.dumps(rec) + "\n")
                log.flush()
                acc.zero_()
                n, wait = 0, 0.0
    save(steps)
    log.close()
    val_log.close()


# -- the codes ------------------------------------------------------------------


def load(
    path: Path, device: str
) -> tuple[RunConf, dict[str, Any], TubeletVAE, JEPAModules]:
    """The run's config (PA's, on ``device``), its ``pa.json``, and the VAE
    and PA at the checkpoint ``path`` (``<run>/ckpt/<t>.pt``)."""
    run = path.parent.parent
    d = yaml.safe_load((run / "config.yaml").read_text())
    d["device"] = device
    conf = from_dict(d)
    settings = json.loads((run / "pa.json").read_text())
    norm = str(settings.get("norm", "pre"))
    enc_width_raw = settings.get("enc_width")
    enc_width = None if enc_width_raw is None else int(enc_width_raw)
    enc_blocks_raw = settings.get("enc_blocks")
    enc_blocks = None if enc_blocks_raw is None else int(enc_blocks_raw)
    conf = resolve_conf(conf, enc_width)
    v, p = settings["vae"], settings["predictor"]
    vae = TubeletVAE(Shape(**v["shape"]), v["width"])
    mods = build(
        conf, seed=conf.seed, pred_width=p["width"], pred_blocks=p["blocks"],
        layer_scale=settings.get("layer_scale"),
        linear_pred=bool(settings.get("linear_pred", False)),
        norm=norm, enc_width=enc_width, enc_blocks=enc_blocks,
        enc_mask_token=bool(settings.get("enc_mask_token", False)),
    )  # fmt: skip
    ckpt.load_eval(path, {"vae": vae, **mods.modules()})
    for mod in mods.modules().values():
        mod.eval()
    return conf, settings, vae.to(device).eval(), mods


def _check_size(x: Tensor) -> None:
    if x.shape[-1] != SIZE:
        raise ValueError(
            f"the VAE reads stacks of {SIZE} px, not {x.shape[-1]}: "
            "pass --hires-data <the 128 px data_version>"
        )


def h_fn(arg: str, device: str) -> Callable[[Tensor], Tensor]:
    r"""``fnd_dyn``'s factory of PA's code (``--places ... --pca
    --hires-data``): the map from the 128 px stacks u8 ``(B, 8, 3, S, S)``
    to the encoder's every token $\mathrm{vec}(h)$ ``(B, |Ω| w)`` float32
    of the checkpoint ``arg``, its input the tokens of the same checkpoint's
    VAE (``tok_vae.tokens``), no mask, ``fnd_jepa.EVAL_BATCH`` at a time.
    ``arg`` = ``"<PA's ckpt>,<VAE's ckpt>"`` takes the encoder of the first
    and the VAE of the second (the descriptive control of step 0's encoder
    on a later step's tokens).

    Raises:
        ValueError: (of a call) The stacks are not of ``SIZE`` px.
    """
    pa_path, _, vae_path = arg.partition(",")
    conf, settings, vae, mods = load(Path(pa_path), device)
    if vae_path:
        vae = load(Path(vae_path), device)[2]
    heads = conf.model.head_count
    times = int(settings.get("times", conf.data.tours.frames // fnd_jepa.TUBELET))
    pullback = bool(settings.get("pullback", False))
    causal = bool(settings.get("causal", False))
    final_ln = bool(settings.get("final_ln", True))

    @torch.no_grad()
    def fn(x: Tensor) -> Tensor:
        _check_size(x)
        out = [
            encode_pa(
                mods, _vae_tokens(vae, c.to(device), pullback=pullback), heads,
                times=times, causal=causal, final_ln=final_ln,
            ).flatten(1)
            for c in x.split(fnd_jepa.EVAL_BATCH)
        ]  # fmt: skip
        return torch.cat(out).float()

    return fn


def vae_fn(arg: str, device: str) -> Callable[[Tensor], Tensor]:
    """``fnd_dyn``'s factory of the code ``vae`` (``--places ... --pca
    --hires-data``): the map from the 128 px stacks u8 ``(B, 8, 3, S, S)``
    to the tokens of the checkpoint ``arg``'s VAE (``tok_vae.tokens``: $\\mu$,
    of ``t8c8`` merged 2 x 2; pullback-scaled when ``pullback`` is enabled)
    flattened ``(B, 8192)`` float32, ``fnd_jepa.EVAL_BATCH`` at a time.

    Raises:
        ValueError: (of a call) The stacks are not of ``SIZE`` px.
    """
    _, settings, vae, _ = load(Path(arg), device)
    pullback = bool(settings.get("pullback", False))

    def fn(x: Tensor) -> Tensor:
        _check_size(x)
        out = [_vae_tokens(vae, c.to(device), pullback=pullback).flatten(1)
               for c in x.split(fnd_jepa.EVAL_BATCH)]  # fmt: skip
        return torch.cat(out).float()

    return fn


def vae_halves(arg: str, device: str) -> HalfFn:
    r"""``fnd_guard now``'s half-view code factory for the VAE tokens
    (``--hires-data``): maps 128 px stacks u8 ``(B, 8, 3, S, S)`` and ``half``
    to ``float32 (B, 128 * 32)`` keeping only the ``half_keep(half)`` token
    positions (strictly zero leakage from the opposite half because the
    tubelet VAE is closed within each tubelet).

    Raises:
        ValueError: (of a call) Stacks are not ``SIZE`` px or ``half`` is
            unknown.
    """
    from exp.vision.fnd_guard import HALVES, half_keep

    conf, settings, vae, _ = load(Path(arg), device)
    times = int(settings.get("times", conf.data.tours.frames // fnd_jepa.TUBELET))
    grid = int(settings.get("grid", conf.data.tours.size // conf.model.patch))
    pullback = bool(settings.get("pullback", False))
    keeps = {
        h: half_keep(h, (times, grid, grid)).flatten().nonzero().squeeze(1).to(device)
        for h in HALVES
    }

    @torch.no_grad()
    def fn(x: Tensor, half: str) -> Tensor:
        _check_size(x)
        if half not in keeps:
            raise ValueError(f"no half {half!r} (of {HALVES})")
        idx = keeps[half]
        out = [
            _vae_tokens(vae, c.to(device), pullback=pullback)[:, idx].flatten(1)
            for c in x.split(fnd_jepa.EVAL_BATCH)
        ]
        return torch.cat(out).float()

    return fn


def h_halves(arg: str, device: str) -> HalfFn:
    r"""``fnd_guard now``'s half-view code factory for the PA encoder
    (``--hires-data``): maps 128 px stacks u8 ``(B, 8, 3, S, S)`` and ``half``
    to ``float32 (B, 128 * enc_width)`` by passing only ``half_keep(half)``
    visible tokens through the PA encoder (strictly zero leakage from the
    opposite half). Supports ``"<PA ckpt>,<VAE ckpt>"`` for ``init-h@vae``.

    Raises:
        ValueError: (of a call) Stacks are not ``SIZE`` px or ``half`` is
            unknown.
    """
    from exp.vision.fnd_guard import HALVES, half_keep

    pa_path, _, vae_path = arg.partition(",")
    conf, settings, vae, mods = load(Path(pa_path), device)
    if vae_path:
        vae = load(Path(vae_path), device)[2]
    heads = conf.model.head_count
    times = int(settings.get("times", conf.data.tours.frames // fnd_jepa.TUBELET))
    grid = int(settings.get("grid", conf.data.tours.size // conf.model.patch))
    pullback = bool(settings.get("pullback", False))
    causal = bool(settings.get("causal", False))
    final_ln = bool(settings.get("final_ln", True))
    enc_mt = has_enc_mask_token(mods.encoder)
    half_masks = {h: ~half_keep(h, (times, grid, grid)).flatten() for h in HALVES}
    keeps = {h: (~half_masks[h]).nonzero().squeeze(1).to(device) for h in HALVES}

    @torch.no_grad()
    def fn(x: Tensor, half: str) -> Tensor:
        _check_size(x)
        if half not in keeps:
            raise ValueError(f"no half {half!r} (of {HALVES})")
        idx = keeps[half]
        out: list[Tensor] = []
        for c in x.split(fnd_jepa.EVAL_BATCH):
            toks = _vae_tokens(vae, c.to(device), pullback=pullback)
            if enc_mt:
                hidden = half_masks[half].to(device).expand(len(c), -1)
                toks_vis = torch.where(hidden[..., None], 0.0, toks)
                h = encode_pa(
                    mods, toks_vis, heads, times=times, causal=causal,
                    final_ln=final_ln, hidden=hidden,
                )[:, idx]  # fmt: skip
            else:
                keep = idx.expand(len(c), -1)
                h = encode_pa(
                    mods, toks, heads, keep, times=times, causal=causal,
                    final_ln=final_ln,
                )  # fmt: skip
            out.append(h.flatten(1))
        return torch.cat(out).float()

    return fn


STATE_HORIZONS = (0.0, 2.0, 4.0)  # log2(delta): 0.2 s, 0.8 s, 3.2 s ahead


def state_fn(arg: str, device: str) -> Callable[[Tensor], Tensor]:
    r"""``fnd_dyn``'s factory of PA's Koopman predictive state
    $\Phi_{\mathrm{PA}}(x) = [y(x),\; \hat y(+0.2\text{s}),\;
    \hat y(+0.8\text{s}),\; \hat y(+3.2\text{s})]$ ``(B, 14336)`` float32:
    the orthogonal skip concatenation of the pullback VAE tokens $y$ and PA's
    multi-horizon linear predictions from the frontier token $h_3$
    (``LinearKoopmanPredictor``). Supports ``"<PA ckpt>,<VAE ckpt>"`` for the
    ``init-h@vae`` control (step-0 PA encoder+predictor on step-6000 VAE).
    """
    pa_path, _, vae_path = arg.partition(",")
    conf, settings, vae, mods = load(Path(pa_path), device)
    if vae_path:
        vae = load(Path(vae_path), device)[2]
    pred = mods.predictor
    if not isinstance(pred, LinearKoopmanPredictor):
        raise ValueError("state_fn requires a LinearKoopmanPredictor checkpoint")
    heads = conf.model.head_count
    times = int(settings.get("times", conf.data.tours.frames // fnd_jepa.TUBELET))
    pullback = bool(settings.get("pullback", False))
    causal = bool(settings.get("causal", False))
    final_ln = bool(settings.get("final_ln", True))

    @torch.no_grad()
    def fn(x: Tensor) -> Tensor:
        _check_size(x)
        out: list[Tensor] = []
        for c in x.split(fnd_jepa.EVAL_BATCH):
            toks = _vae_tokens(vae, c.to(device), pullback=pullback)
            h = encode_pa(
                mods, toks, heads, times=times, causal=causal, final_ln=final_ln
            )
            per_t = h.shape[1] // times
            h_last = h[:, -per_t:]
            b = len(c)
            preds = [
                pred.predict(h_last, torch.full((b,), tau, device=device)).flatten(1)
                for tau in STATE_HORIZONS
            ]
            out.append(torch.cat([toks.flatten(1), *preds], dim=1))
        return torch.cat(out).float()

    return fn


# -- the CLI --------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m exp.vision.pa")
    ap.add_argument("--hires-data", required=True, help="the 128 px data_version")
    ap.add_argument("--root", type=Path, help="its data (default: tours_root)")
    ap.add_argument("--shape", choices=list(SHAPES), required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--pa-lr", type=float, help="PA learning rate (default: --lr)")
    ap.add_argument(
        "--s-max", type=int, default=S_MAX, help="Es/Gs max tubelet spacing"
    )
    ap.add_argument("--vis-weight", type=float, default=0.0,
                    help="weight of visible-token reconstruction term")  # fmt: skip
    ap.add_argument("--pullback", action="store_true",
                    help="scale VAE mu by detached decoder Jacobian RMS (pullback metric)")  # fmt: skip
    ap.add_argument("--causal", action="store_true",
                    help="causal temporal attention in PA encoder")  # fmt: skip
    ap.add_argument("--layer-scale", type=float,
                    help="initial LayerScale on PA encoder residual branches")  # fmt: skip
    ap.add_argument("--no-final-ln", action="store_true",
                    help="omit final token-wise LayerNorm at PA encoder output")  # fmt: skip
    ap.add_argument("--beta", type=float, default=1.0,
                    help="KL weight in tubelet VAE negative ELBO")  # fmt: skip
    ap.add_argument("--norm", choices=NORMS, default="pre",
                    help="PA encoder normalization scheme")  # fmt: skip
    ap.add_argument("--enc-width", type=int,
                    help="PA encoder width (overrides config model.width)")  # fmt: skip
    ap.add_argument("--enc-blocks", type=int,
                    help="total PA encoder blocks (overrides 4 * model.blocks)")  # fmt: skip
    ap.add_argument("--enc-mask-token", action="store_true",
                    help="replace masked PA encoder tokens with learned mask_token (fixed seq len)")  # fmt: skip
    ap.add_argument("--precision", choices=PRECISIONS, default="fp32",
                    help="training precision (fp32, tf32, or bf16 autocast)")  # fmt: skip
    ap.add_argument("--compile", action="store_true",
                    help="compile model forward/backward with torch.compile")  # fmt: skip
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro-batch", type=int, help="gradient accumulation chunk size")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--vae-width", type=int, default=tok_vae.WIDTH)
    ap.add_argument("--pred-width", type=int, default=PRED_WIDTH)
    ap.add_argument("--pred-blocks", type=int, default=PRED_BLOCKS)
    ap.add_argument("--config", type=Path, help="PA's config.yaml (default: v16)")
    ap.add_argument("--patch", type=int, default=PATCH)
    ap.add_argument("--val-count", type=int, help="default: fnd_val.VAL_COUNT")
    ap.add_argument("--held-count", type=int, help="default: fnd_val.HELD_COUNT")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--checkpoint-blocks", action="store_true",
                    help="compute the encoder's blocks again in the backward")  # fmt: skip
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    d = v16_config() if a.config is None else yaml.safe_load(a.config.read_text())
    d["device"] = a.device
    d["model"]["patch"] = a.patch
    d["seed"] = a.seed
    train(from_dict(d), a.out, root=a.root or tours_root(a.hires_data),
          hires_data=a.hires_data, shape=SHAPES[a.shape], arm=a.arm, lr=a.lr,
          steps=a.steps, batch=a.batch, warmup=a.warmup, log_every=a.log_every,
          vae_width=a.vae_width, pred_width=a.pred_width, pred_blocks=a.pred_blocks,
          val_count=a.val_count, held_count=a.held_count,
          checkpoint_blocks=a.checkpoint_blocks, micro_batch=a.micro_batch,
          pa_lr=a.pa_lr, s_max=a.s_max, vis_weight=a.vis_weight,
          pullback=a.pullback, causal=a.causal, layer_scale=a.layer_scale,
          final_ln=not a.no_final_ln, beta=a.beta, norm=a.norm,
          enc_width=a.enc_width, enc_blocks=a.enc_blocks,
          enc_mask_token=a.enc_mask_token, precision=a.precision,
          compile_model=a.compile)  # fmt: skip
    return a.out


if __name__ == "__main__":
    main()
