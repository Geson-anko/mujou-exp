r"""The JEPA's recipe, item by item (``plans/jepa-audit.md``): one module
whose every choice is a named field of ``Recipe``, so that a run walks from
V-JEPA's recipe (``VJEPA``) to the foundation's (``FOUNDATION``) one item at
a time. The parts that do not differ between the two (the tubelet tokens, the
ViT, the predictor's form, V-JEPA's multi-block masks over the stack's times,
the spacings, SIGReg's statistic, the stacks drawn) are the foundation's
(``fnd_jepa``); with ``FOUNDATION`` a step is ``fnd_jepa.fnd_terms``'s,
value for value.

**The items** (the audit's table; ``Recipe``):

- ``target_from`` (1): the target side's encoder, ``"online"`` (the one
  learned; LeJEPA, the foundation) or ``"ema"`` (its exponential moving
  average $\bar\theta \leftarrow m \bar\theta + (1 - m) \theta$ after each
  step, $m$ linear from ``ema[0]`` to ``ema[1]`` over the run; V-JEPA's
  0.998 to 1).
- ``stop_grad`` (1): no gradient through the targets (V-JEPA's; implied by
  ``"ema"``, whose encoder takes no gradient).
- ``target`` (4): the tokens predicted, ``"fixed"`` $t_\omega = R h_\omega
  \in \mathbb{R}^{16}$ (the foundation's fixed $R$) or ``"full"`` $h_\omega
  \in \mathbb{R}^{w}$, the encoder's output after its last ``LayerNorm``
  (V-JEPA's, I-JEPA's: the target encoder's output). The predictor's
  ``out`` maps to that width.
- ``target_norm`` (4): ``"layer"`` each target token standardized over its
  coordinates without an affine map, $(y - \bar y) / \sqrt{s^2 + 10^{-5}}$
  (``F.layer_norm``; V-JEPA's and I-JEPA's ``forward_target``, on top of the
  encoder's last ``LayerNorm``, whose learned gain it undoes), or
  ``"none"`` (the foundation's).
- ``loss`` (6): each hidden token's error, ``"l2"`` the mean square over its
  coordinates (the foundation's, I-JEPA's) or ``"l1"`` the mean absolute
  (V-JEPA's).
- ``sigreg_on`` (2) and ``mix`` (3): ``"mix"`` SIGReg of $z = W
  \mathrm{vec}(R h)$ of the online encoder (the foundation's), $W$ the
  square ``"gaussian"`` (the foundation's, of condition number about
  12000) or ``"orthogonal"`` (its Q factor); ``"none"``, no SIGReg (V-JEPA's).
- ``sigreg_on`` ``"pooled"`` and ``"tokens"`` (LeJEPA's form, 1-3): SIGReg
  of a learned head $g$ (``Head``: LeJEPA's projector, ``Linear`` ->
  ``BatchNorm1d`` -> ReLU twice, then ``Linear``, $w \to$ ``HEAD_HIDDEN``
  $\to$ ``HEAD_HIDDEN`` $\to$ ``HEAD_DIM``) of the online encoder, a
  sample per stack $g(\frac{1}{|\Omega|} \sum_\omega h_\omega)$
  (``"pooled"``, $N = B$) or per token $g(h_\omega)$ (``"tokens"``, $N =
  B |\Omega|$), along ``HEAD_DIM``-dimensional directions; the encoder is
  read before the head (LeJEPA's backbone).
- ``lam`` (10): $L = (1 - \lambda) L_{\mathrm{pred}} + \lambda S$; 0 of
  ``"none"``.
- ``masks`` (8): ``"split"`` a stack one mask, the first half of a batch
  short and the rest long (the foundation's), or ``"both"`` a stack both
  kinds, the predictor run once a mask (V-JEPA's): the batch of masks is
  ``draw_masks`` of $2B$ (the first $B$ short, then the $B$ long), stack $b$
  under masks $b$ and $B + b$; $L_{\mathrm{pred}}$ is the mean over the
  $2B$.
- ``weight_decay`` (9): AdamW's decoupled decay of the matrices (not the
  biases, the norms nor the mask token), linear from the first to the second
  over the run (V-JEPA's 0.04 to 0.4; the foundation's 0).

V-JEPA computes its schedules over 1.25 times the run; here they end with
it. V-JEPA clips the gradient's norm at 10; no clip here (the anchor's norms
stayed below 0.6, ``plans/jepa-audit.md`` 5). Everything else of a run is ``jepa_iid.train_fnd``'s: AdamW (0.9,
0.999), muP's rates, the warmup and cosine of ``iid.lr_at``, the stacks and
masks of the arm, the checkpoints of ``jepa_iid.ckpt_steps``.

**The code a checkpoint is read by** is the encoder's every token $h$ (the
evaluated representation of I-JEPA, V-JEPA and LeJEPA: the backbone, not
what the loss's regularizer acts on), of the EMA's encoder of an ``"ema"``
run (I-JEPA's and V-JEPA's evaluations read the target encoder), else the
online one (``h_fn``; ``fnd_dyn encode --places ... --pca`` reads its PCA,
as ``pca``'s of the pixels).

``python -m exp.vision.recipe --recipe vjepa --arm T0 --lr 1e-4 --steps 6000
--out <run>`` (each item overridable: ``--target``, ``--loss``, ...).
"""

import argparse
import copy
import json
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F

from exp.lib import ckpt
from exp.lib.metrics import effective_rank
from exp.lib.provenance import configure_determinism, of_diagnosis
from exp.lib.randproj import gaussian_projection
from exp.lib.sigreg import sigreg
from exp.lib.tours.stacks import tours_root
from exp.vision import fnd_jepa
from exp.vision.compose import from_dict, to_dict
from exp.vision.fnd_jepa import complete, context_index, encode
from exp.vision.iid import DRAW_SEED, Units, lr_at
from exp.vision.jepa import (
    BASE_WIDTH,
    PRED_BLOCKS,
    PRED_WIDTH,
    PREDICTOR_SEED,
    W_SEED,
    JEPAModules,
    Mix,
    Predictor,
    _init_predictor,
    directions,
    jepa_mup_lr,
    jepa_mup_roles,
)
from exp.vision.jepa_iid import (
    DIRECTION_SEED,
    DIRECTIONS,
    MASK_SEED,
    SPACING_SEED,
    ckpt_steps,
    v16_config,
)
from exp.vision.models import early_fusion
from exp.vision.schema import RunConf
from exp.vision.schema.model import SIZES

__all__ = [
    "FOUNDATION",
    "RECIPES",
    "VJEPA",
    "Head",
    "Parts",
    "Recipe",
    "build",
    "ema_update",
    "h_fn",
    "load",
    "main",
    "optimizer",
    "ramp",
    "terms",
    "train",
    "val_rows",
]


@dataclass(frozen=True)
class Recipe:
    """The items of a JEPA's recipe (module docstring)."""

    target_from: str = "online"  # "online" | "ema"
    stop_grad: bool = False
    target: str = "fixed"  # "fixed" (R h) | "full" (h)
    target_norm: str = "none"  # "none" | "layer"
    loss: str = "l2"  # "l2" | "l1"
    sigreg_on: str = "mix"  # "mix" | "none" | "pooled" | "tokens"
    mix: str = "gaussian"  # "gaussian" | "orthogonal"
    lam: float = 0.5
    masks: str = "split"  # "split" | "both"
    weight_decay: tuple[float, float] = (0.0, 0.0)
    ema: tuple[float, float] = (1.0, 1.0)

    def check(self) -> None:
        """Raise ``ValueError`` of a field off its choices or of choices
        that do not go together."""
        choices = {
            "target_from": ("online", "ema"),
            "target": ("fixed", "full"),
            "target_norm": ("none", "layer"),
            "loss": ("l2", "l1"),
            "sigreg_on": ("mix", "none", "pooled", "tokens"),
            "mix": ("gaussian", "orthogonal"),
            "masks": ("split", "both"),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(
                    f"{name} is one of {allowed}, not {getattr(self, name)!r}"
                )
        if not 0.0 <= self.lam <= 1.0:
            raise ValueError(f"lam must be in [0, 1], not {self.lam}")
        if self.sigreg_on == "none" and self.lam != 0.0:
            raise ValueError("lam must be 0 without SIGReg")
        if self.target_from == "ema" and not self.stop_grad:
            raise ValueError("an EMA target takes no gradient: stop_grad")
        if not all(0.0 <= m <= 1.0 for m in self.ema):
            raise ValueError(f"ema's momenta must be in [0, 1], not {self.ema}")
        if min(self.weight_decay) < 0.0:
            raise ValueError(f"weight_decay must be >= 0, not {self.weight_decay}")


FOUNDATION = Recipe()  # plans/foundation.md 3
VJEPA = Recipe(
    target_from="ema",
    stop_grad=True,
    target="full",
    target_norm="layer",
    loss="l1",
    sigreg_on="none",
    lam=0.0,
    masks="both",
    weight_decay=(0.04, 0.4),
    ema=(0.998, 1.0),
)
RECIPES = {"foundation": FOUNDATION, "vjepa": VJEPA}
HEAD_SEED = 79  # added to the seed: the head's initial weights
HEAD_HIDDEN = 2048  # the head's hidden width (LeJEPA's projector)
HEAD_DIM = 64  # the head's output: SIGReg's dimension of "pooled", "tokens"


class Head(nn.Sequential):
    """LeJEPA's projector (``sigreg_on`` ``"pooled"``, ``"tokens"``): rows
    ``(N, w)`` to ``(N, HEAD_DIM)``."""

    def __init__(self, width: int) -> None:
        super().__init__(
            nn.Linear(width, HEAD_HIDDEN),
            nn.BatchNorm1d(HEAD_HIDDEN),
            nn.ReLU(),
            nn.Linear(HEAD_HIDDEN, HEAD_HIDDEN),
            nn.BatchNorm1d(HEAD_HIDDEN),
            nn.ReLU(),
            nn.Linear(HEAD_HIDDEN, HEAD_DIM),
        )


def ramp(step: int, steps: int, ends: tuple[float, float]) -> float:
    """The value at ``step`` of the line from ``ends[0]`` (step 0) to
    ``ends[1]`` (step ``steps``)."""
    a, b = ends
    return a + (b - a) * step / max(steps, 1)


# -- modules --------------------------------------------------------------------


@dataclass
class Parts:
    """A recipe's modules: ``jepa`` (the foundation's encoder, $R$,
    predictor and $W$), ``ema`` (the EMA encoder of an ``"ema"`` recipe,
    no parameter learned, else None) and ``head`` (``Head`` of a
    ``"pooled"`` or ``"tokens"`` recipe, else None)."""

    jepa: JEPAModules
    ema: nn.Module | None = None
    head: nn.Module | None = None

    def modules(self) -> dict[str, nn.Module]:
        """The modules by the names of the checkpoints."""
        mods = self.jepa.modules()
        if self.ema is not None:
            mods |= {"ema": self.ema}
        return mods if self.head is None else mods | {"head": self.head}

    def learned(self) -> list[nn.Parameter]:
        """The parameters the optimizer moves (the EMA's are not)."""
        extra = [] if self.head is None else list(self.head.parameters())
        return list(self.jepa.parameters()) + extra

    def reader(self) -> JEPAModules:
        """The JEPA whose encoder a checkpoint is read by (module docstring):
        that of the EMA if any."""
        return self.jepa if self.ema is None else replace(self.jepa, encoder=self.ema)


def orthogonal(d: int, seed: int) -> Tensor:
    """The Q factor ``(d, d)`` of ``gaussian_projection(d, d, seed)``, its
    columns' signs those of $R$'s diagonal (so the same matrix of the same
    seed)."""
    q, r = torch.linalg.qr(gaussian_projection(d, d, seed).double())
    return (q * torch.sign(torch.diagonal(r))).float()


def build(
    conf: RunConf,
    recipe: Recipe,
    *,
    seed: int,
    pred_width: int = PRED_WIDTH,
    pred_blocks: int = PRED_BLOCKS,
) -> Parts:
    r"""The modules of ``recipe`` on ``conf.device``: ``fnd_jepa.build_fnd``
    (the same weights of the same seed); of ``"full"`` the predictor drawn
    again as ``build_jepa`` draws it (``seed + PREDICTOR_SEED``, its
    ``out`` to the encoder's width; muP's $k_w^{-1/2}$ on ``embed``); of
    ``"orthogonal"`` $W$ the Q factor of the same draw; of ``"ema"`` the EMA
    encoder, a copy of the encoder; of ``"pooled"``, ``"tokens"`` the head
    (``Head``, PyTorch's initialization of ``seed + HEAD_SEED``)."""
    recipe.check()
    mods = fnd_jepa.build_fnd(
        conf, seed=seed, pred_width=pred_width, pred_blocks=pred_blocks
    )
    m, t = conf.model, conf.data.tours
    dev = torch.device(conf.device)
    if recipe.target == "full":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + PREDICTOR_SEED)
            pred = Predictor(
                width_in=m.width,
                grid=t.size // m.patch,
                dim=pred_width,
                depth=pred_blocks,
                out_dim=m.width,
            )
            _init_predictor(pred)
        if m.param == "mup":
            with torch.no_grad():
                pred.embed.weight.mul_((m.width / BASE_WIDTH) ** -0.5)
        mods.predictor = pred.to(dev)
    if recipe.mix == "orthogonal":
        tokens = (t.frames // fnd_jepa.TUBELET) * (t.size // m.patch) ** 2
        mods.mix = Mix(orthogonal(tokens * fnd_jepa.TOKEN_DIM, W_SEED)).to(dev)
    ema = head = None
    if recipe.target_from == "ema":
        ema = copy.deepcopy(mods.encoder).requires_grad_(False)
    if recipe.sigreg_on in ("pooled", "tokens"):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + HEAD_SEED)
            head = Head(m.width).to(dev)
    return Parts(mods, ema, head)


@torch.no_grad()
def ema_update(ema: nn.Module, online: nn.Module, momentum: float) -> None:
    r"""$\bar\theta \leftarrow m \bar\theta + (1 - m) \theta$ of each
    parameter, in place."""
    for e, o in zip(ema.parameters(), online.parameters(), strict=True):
        e.lerp_(o, 1.0 - momentum)


def optimizer(parts: Parts, conf: RunConf, lr: float) -> torch.optim.AdamW:
    """AdamW (0.9, 0.999, eps 1e-8) of the learned parameters, a group per
    muP rate multiplier and per decay (``decay``: the matrices, of muP's
    roles other than ``"vector"``); the decay itself is set each step
    (``train``)."""
    mods = parts.jepa
    mult = jepa_mup_lr(mods, conf.model.width) if conf.model.param == "mup" else {}
    roles = jepa_mup_roles(mods)
    by: dict[tuple[float, bool], list[nn.Parameter]] = {}
    for p in mods.parameters():
        by.setdefault((mult.get(p, 1.0), roles[p] != "vector"), []).append(p)
    groups = [
        {"params": ps, "lr": lr * m, "mult": m, "decay": decay, "weight_decay": 0.0}
        for (m, decay), ps in by.items()
    ]
    if parts.head is not None:  # outside muP: the base rate, its matrices decayed
        for decay in (True, False):
            ps = [p for p in parts.head.parameters() if (p.dim() == 2) == decay]
            groups.append({"params": ps, "lr": lr, "mult": 1.0, "decay": decay,
                           "weight_decay": 0.0})  # fmt: skip
    return torch.optim.AdamW(groups, lr=lr, weight_decay=0.0)


# -- the loss -------------------------------------------------------------------


def terms(
    parts: Parts,
    recipe: Recipe,
    x: Tensor,
    hidden: Tensor,
    dirs: Tensor,
    *,
    heads: int,
    times: int,
    ell: Tensor | None = None,
    again: bool = False,
) -> dict[str, Tensor]:
    r"""The loss of ``recipe`` (module docstring) of the stacks ``x`` u8
    ``(B, n, 3, H, W)`` under the masks ``hidden`` ``(rB, |Ω|)`` ($r$ = 1,
    or 2 of ``"both"``: stack $b$ under masks $b + iB$), SIGReg's directions
    ``dirs`` ``(M, D)``, the scales ``ell`` ``(B,)`` (or None) and the
    checkpointing ``again``: ``loss``, ``pred``, ``sigreg`` (0 of
    ``"none"``); detached, each mask's error ``per`` ``(rB,)``, the targets
    ``targets`` ``(B, |Ω|, d)``, the predictor's ``predictions`` ``(rB,
    |Ω|, d)`` (read at the hidden tokens) and SIGReg's samples ``z``
    (``(B, D)`` of ``"mix"``, ``(B, HEAD_DIM)`` of ``"pooled"``, ``(B |Ω|,
    HEAD_DIM)`` of ``"tokens"``, ``(B, 0)`` of ``"none"``)."""
    mods = parts.jepa
    images = early_fusion(x)
    b = x.shape[0]
    online = None
    if recipe.target_from == "online" or recipe.sigreg_on != "none":
        online = encode(mods, images, heads, again=again)  # (B, |Ω|, w)
    if parts.ema is not None:
        with torch.no_grad():
            h = encode(parts.reader(), images, heads)
    else:
        assert online is not None
        h = online
    target = mods.proj(h) if recipe.target == "fixed" else h
    if recipe.target_norm == "layer":
        target = F.layer_norm(target, target.shape[-1:])
    if recipe.stop_grad:
        target = target.detach()
    z = target.new_zeros(b, 0)  # no SIGReg: no code
    if recipe.sigreg_on == "mix":
        assert online is not None and mods.mix is not None
        z = mods.mix(mods.proj(online).flatten(1))  # (B, D)
    elif recipe.sigreg_on != "none":
        assert online is not None and parts.head is not None
        rows = online.mean(1) if recipe.sigreg_on == "pooled" else online.flatten(0, 1)
        z = parts.head(rows)  # (B, HEAD_DIM) or (B |Ω|, HEAD_DIM)
    r = hidden.shape[0] // b
    keep, valid, slot = context_index(hidden)
    context = encode(mods, images.repeat(r, 1, 1, 1), heads, keep, valid, again=again)
    ell_r = None if ell is None else ell.repeat(r)
    t_hat = complete(mods, context, slot, hidden, times, ell_r)
    diff = t_hat - target.repeat(r, 1, 1)
    err = diff.square().mean(-1) if recipe.loss == "l2" else diff.abs().mean(-1)
    per = (err * hidden).sum(1) / hidden.sum(1)
    pred = per.mean()
    s = sigreg(z, z[:0], dirs) if recipe.sigreg_on != "none" else pred.new_zeros(())
    return {
        "loss": (1 - recipe.lam) * pred + recipe.lam * s,
        "pred": pred,
        "sigreg": s,
        "per": per.detach(),
        "targets": target.detach(),
        "predictions": t_hat.detach(),
        "z": z.detach(),
    }


# -- the validation video -------------------------------------------------------


@torch.no_grad()
def val_rows(
    parts: Parts, recipe: Recipe, vs: Any, *, heads: int, times: int, scaled: bool
) -> dict[str, float]:
    r"""The numbers of the validation video ``vs`` (``fnd_val.ValSet``) of a
    recipe's run: ``val_pred`` (the recipe's error, its mean over the
    stacks, one mask each), ``val_rel`` ($\sum \lVert \hat y - y \rVert^2 /
    \sum \lVert y - \bar y_\omega \rVert^2$ over the hidden tokens, the
    predictor's $R_{\mathrm{clim}}$ of its own targets), ``y_var`` (the mean
    over the targets' coordinates of their variance over the stacks: 0 of a
    collapse) and ``rank`` (``metrics.effective_rank`` of the read encoder's
    mean token of the held stacks)."""
    dev = parts.jepa.parameters()[0].device
    dirs = torch.zeros(0, 1, device=dev)
    lone = replace(recipe, sigreg_on="none", lam=0.0)
    per, sq, ys = [], [], []
    for i in range(0, len(vs.stacks), fnd_jepa.EVAL_BATCH):
        x = vs.stacks[i : i + fnd_jepa.EVAL_BATCH].to(dev)
        hidden = vs.masks[i : i + fnd_jepa.EVAL_BATCH].to(dev)
        s = vs.spacing[i : i + fnd_jepa.EVAL_BATCH].to(dev)
        ell = s.double().log2() if scaled else None
        out = terms(parts, lone, x, hidden, dirs, heads=heads, times=times, ell=ell)
        per.append(out["per"])
        ys.append(out["targets"].double())
        diff = out["predictions"] - out["targets"]
        sq.append((diff.square().sum(-1) * hidden).double())
    y = torch.cat(ys)  # (V, |Ω|, d)
    hidden = vs.masks.to(dev)
    dev2 = (y - y.mean(0)).square().sum(-1) * hidden
    pooled = []
    for chunk in vs.held.split(fnd_jepa.EVAL_BATCH):
        h = encode(parts.reader(), early_fusion(chunk.to(dev)), heads)
        pooled.append(h.mean(1).double())
    return {
        "val_pred": float(torch.cat(per).mean()),
        "val_rel": float(torch.cat(sq).sum() / dev2.sum()),
        "y_var": float(y.flatten(1).var(0).mean()),
        "rank": float(effective_rank(torch.cat(pooled))),
    }


# -- a run ----------------------------------------------------------------------


def train(
    conf: RunConf,
    recipe: Recipe,
    out: Path,
    *,
    root: Path,
    arm: str,
    lr: float,
    steps: int,
    batch: int,
    warmup: int,
    s_max: int = fnd_jepa.S_MAX,
    directions_count: int = DIRECTIONS,
    log_every: int = 100,
    checkpoint_blocks: bool = False,
    pred_width: int = PRED_WIDTH,
    pred_blocks: int = PRED_BLOCKS,
) -> None:
    """Learn ``recipe`` of the foundation's ``arm`` into ``out``
    (``config.yaml``, ``recipe.json``, ``train.jsonl``, ``val.jsonl`` and
    ``ckpt/``), the rest as ``jepa_iid.train_fnd``.

    Raises:
        ValueError: ``arm`` is not of ``fnd_jepa.ARMS``, or as
            ``Recipe.check``.
        FloatingPointError: A mean of ``train.jsonl`` is not finite.
    """
    # fnd_val reads jepa_eval, which imports jepa_iid: imported here
    from exp.vision import fnd_val

    recipe.check()
    if arm not in fnd_jepa.ARMS:
        raise ValueError(f"arm is one of {list(fnd_jepa.ARMS)}, not {arm!r}")
    the = fnd_jepa.ARMS[arm]
    dev = torch.device(conf.device)
    t, m = conf.data.tours, conf.model
    times, grid = t.frames // fnd_jepa.TUBELET, t.size // m.patch
    d = times * grid * grid * fnd_jepa.TOKEN_DIM  # D of W
    if recipe.sigreg_on in ("pooled", "tokens"):
        d = HEAD_DIM
    heads, seed, stamps = m.head_count, conf.seed, ckpt_steps(steps)
    r = 2 if recipe.masks == "both" else 1
    settings: dict[str, Any] = {
        "recipe": asdict(recipe),
        "arm": arm,
        "s_max": s_max if the.scaled else 1,
        "tubelet": fnd_jepa.TUBELET,
        "times": times,
        "grid": grid,
        "token_dim": fnd_jepa.TOKEN_DIM,
        "predictor": {"width": pred_width, "blocks": pred_blocks},
        "lr": lr,
        "steps": steps,
        "batch": batch,
        "warmup": warmup,
        "directions": directions_count,
        "checkpoint_blocks": checkpoint_blocks,
        "ckpt_steps": stamps,
        "seeds": {
            "init": seed,
            "draw": seed + DRAW_SEED,
            "spacing": seed + SPACING_SEED if the.scaled else None,
            "mask": seed + MASK_SEED,
            "direction": seed + DIRECTION_SEED,
        },
        "determinism": configure_determinism(conf.device),
    }
    prov = of_diagnosis({})
    settings["provenance"] = {k: v for k, v in prov.items() if k != "settings"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(to_dict(conf), sort_keys=False))
    parts = build(
        conf, recipe, seed=seed, pred_width=pred_width, pred_blocks=pred_blocks
    )
    opt = optimizer(parts, conf, lr)
    params = parts.learned()
    units = Units(conf, root, "all", seed=seed + DRAW_SEED)
    vs = fnd_val.val_set(conf, root, the, s_max=s_max, times=times)
    settings["val"] = {"video": vs.video, "count": len(vs.stacks), "held": len(vs.held)}
    (out / "recipe.json").write_text(json.dumps(settings, indent=1))
    space_gen = torch.Generator().manual_seed(seed + SPACING_SEED)
    mask_gen = torch.Generator().manual_seed(seed + MASK_SEED)
    dir_gen = torch.Generator(device=dev).manual_seed(seed + DIRECTION_SEED)

    def draw() -> tuple[Tensor, Tensor, Tensor]:
        """The next batch: the spacings, the stacks and their masks."""
        s = fnd_jepa.draw_spacings(batch, the, s_max, space_gen)
        x = units.draw_spaced(s)
        hidden = fnd_jepa.draw_masks(r * batch, times, grid, the.timed, mask_gen)[0]
        return s, x, hidden

    start = time.monotonic()
    val_log = (out / "val.jsonl").open("w")

    def save(step: int) -> None:
        frame = step * batch
        ckpt.save_eval(
            out,
            program="recipe",
            group="iid",
            t=round(frame * conf.time.frame, 6),
            frame=frame,
            modules=parts.modules(),
        )
        row = val_rows(parts, recipe, vs, heads=heads, times=times, scaled=the.scaled)
        val_log.write(
            json.dumps({"step": step, **row, "sec": time.monotonic() - start}) + "\n"
        )
        val_log.flush()

    keys = ("loss", "pred", "sigreg", "grad_norm", "y_var", "hidden")
    acc = torch.zeros(len(keys), dtype=torch.float64, device=dev)
    n = 0
    log = (out / "train.jsonl").open("w")
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(draw)
        for step in range(steps):
            if step in stamps:
                save(step)
            s, x, hidden = nxt.result()
            x, hidden = x.to(dev, non_blocking=True), hidden.to(dev)
            nxt = pool.submit(draw)
            ell = s.to(dev).double().log2() if the.scaled else None
            dirs = (
                directions(directions_count, d, dir_gen)
                if recipe.sigreg_on != "none"
                else torch.zeros(0, d, device=dev)
            )
            rate = lr_at(step, lr=lr, warmup=warmup, steps=steps)
            wd = ramp(step, steps, recipe.weight_decay)
            for g in opt.param_groups:
                g["lr"] = rate * g["mult"]
                g["weight_decay"] = wd if g["decay"] else 0.0
            out_t = terms(
                parts,
                recipe,
                x,
                hidden,
                dirs,
                heads=heads,
                times=times,
                ell=ell,
                again=checkpoint_blocks,
            )
            opt.zero_grad(set_to_none=True)
            out_t["loss"].backward()
            norm = torch.nn.utils.clip_grad_norm_(params, math.inf)
            opt.step()
            if parts.ema is not None:
                ema_update(parts.ema, parts.jepa.encoder, ramp(step, steps, recipe.ema))
            y = out_t["targets"]
            row = [out_t[k].detach() for k in ("loss", "pred", "sigreg")]
            row += [norm.detach(), y.flatten(1).var(0).mean(), hidden.float().mean()]
            acc += torch.stack([v.double() for v in row])
            n += 1
            if (step + 1) % log_every == 0 or step + 1 == steps:
                means = (acc / n).tolist()
                if not all(map(math.isfinite, means)):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                rec = {"step": step + 1, **dict(zip(keys, means, strict=True))}
                rec |= {"lr": rate, "wd": wd, "sec": time.monotonic() - start}
                if dev.type == "cuda":
                    rec["max_mem"] = torch.cuda.max_memory_allocated(dev) / 2**30
                log.write(json.dumps(rec) + "\n")
                log.flush()
                acc.zero_()
                n = 0
    save(steps)
    log.close()
    val_log.close()


def load(path: Path, device: str) -> tuple[RunConf, dict[str, Any], Parts]:
    """The run's config (on ``device``), its ``recipe.json`` and its parts
    at the checkpoint ``path`` (``<run>/ckpt/<t>.pt``)."""
    run = path.parent.parent
    d = yaml.safe_load((run / "config.yaml").read_text())
    d["device"] = device
    conf = from_dict(d)
    settings = json.loads((run / "recipe.json").read_text())
    rec = settings["recipe"]
    recipe = Recipe(**rec | {k: tuple(rec[k]) for k in ("weight_decay", "ema")})
    p = settings["predictor"]
    parts = build(
        conf, recipe, seed=conf.seed, pred_width=p["width"], pred_blocks=p["blocks"]
    )
    ckpt.load_eval(path, parts.modules())
    return conf, settings, parts


def h_fn(arg: str, device: str) -> Callable[[Tensor], Tensor]:
    r"""``fnd_dyn``'s factory of a code (``--places ... --pca``): the map
    from stacks u8 ``(B, n, 3, S, S)`` to the read encoder's every token
    $\mathrm{vec}(h)$ ``(B, |Ω| w)`` float32 of the checkpoint ``arg``
    (``<run>/ckpt/<t>.pt``), ``EVAL_BATCH`` at a time, no gradient."""
    conf, _, parts = load(Path(arg), device)
    mods, heads = parts.reader(), conf.model.head_count

    @torch.no_grad()
    def fn(x: Tensor) -> Tensor:
        out = [
            encode(mods, early_fusion(c.to(device)), heads).flatten(1).float()
            for c in x.split(fnd_jepa.EVAL_BATCH)
        ]
        return torch.cat(out)

    return fn


def tokens_fn(arg: str, device: str) -> Callable[[Tensor], Tensor]:
    """``fnd_guard time-r2``'s factory of tokens (``--places``): ``h_fn``'s
    $\\mathrm{vec}(h)$ as the tokens ``(B, T, P, w)``, time-major."""
    conf = load(Path(arg), device)[0]
    times = conf.data.tours.frames // fnd_jepa.TUBELET
    fn = h_fn(arg, device)
    return lambda x: fn(x).unflatten(1, (times, -1, conf.model.width))


def _pair(text: str) -> tuple[float, float]:
    """``a:b`` as ``(a, b)``; ``a`` as ``(a, a)``."""
    a, _, b = text.partition(":")
    return float(a), float(b or a)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--recipe", choices=list(RECIPES), required=True)
    ap.add_argument("--target-from", choices=("online", "ema"))
    ap.add_argument("--stop-grad", action=argparse.BooleanOptionalAction)
    ap.add_argument("--target", choices=("fixed", "full"))
    ap.add_argument("--target-norm", choices=("none", "layer"))
    ap.add_argument("--loss", choices=("l2", "l1"))
    ap.add_argument("--sigreg-on", choices=("mix", "none", "pooled", "tokens"))
    ap.add_argument("--mix", choices=("gaussian", "orthogonal"))
    ap.add_argument("--lam", type=float)
    ap.add_argument("--masks", choices=("split", "both"))
    ap.add_argument("--weight-decay", type=_pair, help="a:b (linear) or a")
    ap.add_argument("--ema", type=_pair, help="a:b (linear) or a")
    ap.add_argument(
        "--config", type=Path, help="a run's config.yaml (default: v16_config)"
    )
    ap.add_argument("--arm", choices=list(fnd_jepa.ARMS), required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--s-max", type=int, default=fnd_jepa.S_MAX)
    ap.add_argument("--directions", type=int, default=DIRECTIONS, help="M")
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--size", choices=SIZES, help="instead of the config's model.size")
    ap.add_argument("--pred-width", type=int, default=PRED_WIDTH)
    ap.add_argument("--pred-blocks", type=int, default=PRED_BLOCKS)
    ap.add_argument("--checkpoint-blocks", action="store_true")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, help="instead of the config's")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--root", type=Path, help="the data (default: tours_root)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    over = {
        k: getattr(args, k)
        for k in (
            "target_from",
            "stop_grad",
            "target",
            "target_norm",
            "loss",
            "sigreg_on",
            "mix",
            "lam",
            "masks",
            "weight_decay",
            "ema",
        )
        if getattr(args, k) is not None
    }
    recipe = replace(RECIPES[args.recipe], **over)
    d = v16_config() if args.config is None else yaml.safe_load(args.config.read_text())
    d["device"] = args.device
    d["model"]["patch"] = args.patch
    if args.seed is not None:
        d["seed"] = args.seed
    if args.size is not None:
        d["model"]["size"] = args.size
    conf = from_dict(d)
    root = tours_root(conf.data.tours.data_version) if args.root is None else args.root
    train(
        conf,
        recipe,
        args.out,
        root=root,
        arm=args.arm,
        lr=args.lr,
        steps=args.steps,
        batch=args.batch,
        warmup=args.warmup,
        s_max=args.s_max,
        directions_count=args.directions,
        log_every=args.log_every,
        checkpoint_blocks=args.checkpoint_blocks,
        pred_width=args.pred_width,
        pred_blocks=args.pred_blocks,
    )


if __name__ == "__main__":
    main()
