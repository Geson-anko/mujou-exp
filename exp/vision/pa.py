r"""The second level of the VAE -> PA stage (``plans/vae-pa.md`` 2.3, 2.4,
8, 9.3; P1): the predictive architecture (PA) that completes the hidden
tokens of the VAE's latent space, learned together with the VAE
(``tok_vae``) in one step, no SIGReg, no EMA.

**One step** (``joint_terms``): a batch of 128 px stacks drawn i.i.d. from
the training videos (``iid.Units`` of ``"all"`` on the 128 px data,
``hi128.hires_conf``) -> the VAE's negative ELBO $-\mathcal{L}$ a stack
(``tok_vae.neg_elbo``) -> its $\mu$ detached and merged (``tok_vae.merge``:
256 tokens x 32, no standardization) -> PA's loss under the arm's masks.
The loss is

$$L = -\mathcal{L} / D + L_{\mathrm{PA}},$$

$D$ = 393216 the values of a stack (the ELBO a dimension), one backward,
one AdamW. $\mu$ enters PA detached, so the VAE's gradient is that of its
ELBO alone and PA's of its loss alone (the targets move as the VAE learns;
PA cannot move them).

**The encoder** is the rebuild's anchor's ViT (``recipe``'s VJEPA run: the
config of ``jepa_iid.v16_config``, patch ``PATCH`` = 8, so the same width,
blocks, heads and muP; ``jepa.build_jepa`` of ``seed``) with its patch
embedding replaced by ``MuEmbed``: a ``Linear`` 32 -> width (LeCun's
truncated normal of ``seed + fnd_jepa.EMBED_SEED``, zero bias, muP's input)
plus the fixed positions ``jepa.sincos_3d``. The context side passes only
the visible tokens (``fnd_jepa.encode`` with ``keep``).

**The predictor** is the rebuild's default (width ``PRED_WIDTH`` = 256,
``PRED_BLOCKS`` = 4 blocks, ``fnd_jepa.complete``): the encoder's visible
tokens embedded, the mask token at the hidden positions, plus the positions,
to the 32 coordinates of every position (read at the hidden ones).

**PA's loss** (``pa_terms``): $L_{\mathrm{PA}} = \frac1B \sum_b
\frac{1}{|U_b|} \sum_{\omega \in U_b} \frac{1}{32} \lVert \hat y_{b,\omega}
- y_{b,\omega} \rVert^2$, $y$ the tokens (the input's own), $U_b$ the hidden
positions; the visible targets take no part.

**The masks** are the foundation's multi-block (``fnd_jepa.draw_masks``:
the first half of a batch short, the rest long) of the arm ``T0`` (every
block over every time) or ``S1`` (the blocks' lengths drawn), $s$ = 1.

**A run** (``train``): AdamW (0.9, 0.999), no weight decay, one rate for
both (muP's multipliers of PA, ``jepa.jepa_mup_lr``; 1 of the VAE), the
warmup and cosine of ``iid.lr_at``; the checkpoints (the VAE and PA in one
file) of ``jepa_iid.ckpt_steps`` (0, 1000, 2000, 4000, 6000 of 6000 steps).
At each, of the validation video (``PAVal``: the places and masks of
``fnd_val.val_set``, ``fnd_val.VAL_SEED``) ``val.jsonl``: of the VAE on the
completion stacks (the noise of ``VAE_VAL_SEED``) ``val_loss`` (the negative
ELBO a stack, nats), ``val_nll``, ``val_kl``, ``val_mse`` (the mean over
the values of $(\hat y(\mu) - (x + \frac12) / 256)^2$), ``kl_channels``
(each channel's KL, its mean over the stacks and tokens), ``used`` (those
above ``USED_KL`` = 0.01 nat) and ``log_sigma``; of PA ``val_pred`` (its
loss), ``val_rel`` ($\sum \lVert \hat y - y \rVert^2 / \sum \lVert y -
\bar y_\omega \rVert^2$ over the hidden tokens, $\bar y_\omega$ token
$\omega$'s mean over the stacks: ``recipe.val_rows``'s), ``y_var`` and
``rank`` (``metrics.effective_rank`` of the encoder's mean token of the
held stacks, whose last frames are spread evenly); and ``recon/<step>.png``
(``PICTURE_STACKS`` held stacks, each a row of its frames and a row of their
decoding from $\mu$).

**The codes of a checkpoint** (``fnd_dyn encode --places <name> <fn> <ckpt>
--pca --hires-data <dv>``): ``h_fn`` (PA: the 128 px stacks -> the VAE's
tokens -> the encoder of every token, no mask, ``(B, 256 w)``; of
``<PA's ckpt>,<VAE's ckpt>`` the encoder of one on the tokens of the other)
and ``vae_fn`` (``vae``: the VAE's tokens, ``(B, 8192)``)::

    python -m exp.vision.pa --hires-data <dv> --shape t16c32 --arm S1 --lr 1e-4 \
        --steps 6000 --out runs/vae-pa/t16c32-S1-lr1e-4 [--batch 128] [--seed 0] \
        [--checkpoint-blocks]
"""

import argparse
import json
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, override

import torch
import yaml
from torch import Tensor, nn

from exp.lib import ckpt
from exp.lib.metrics import effective_rank
from exp.lib.png import write_png
from exp.lib.provenance import configure_determinism, of_diagnosis
from exp.lib.tours.stacks import tours_root
from exp.lib.tours.walking_tours import videos
from exp.lib.video_io import U8Reader
from exp.vision import fnd_jepa, tok_vae
from exp.vision.compose import from_dict, to_dict
from exp.vision.dyn_eval import DynConf, split_videos
from exp.vision.fnd_jepa import complete, context_index, encode
from exp.vision.hi128 import hires_conf
from exp.vision.iid import DRAW_SEED, NOISE_SEED, Units, lr_at
from exp.vision.jepa import (
    PRED_BLOCKS,
    PRED_WIDTH,
    JEPAModules,
    TokenEncoder,
    build_jepa,
    jepa_mup_lr,
    sincos_3d,
)
from exp.vision.jepa_iid import MASK_SEED, ckpt_steps, v16_config
from exp.vision.models import PatchEmbed
from exp.vision.schema.run import RunConf
from exp.vision.tok_vae import SHAPES, TUBELET, Shape, TubeletVAE

__all__ = [
    "ARMS",
    "PATCH",
    "SIZE",
    "TOKEN_DIM",
    "MuEmbed",
    "PAVal",
    "build",
    "h_fn",
    "joint_terms",
    "load",
    "main",
    "pa_terms",
    "pa_val",
    "train",
    "vae_fn",
    "val_rows",
]

PATCH = 8  # the anchor's patch (job_recipe.sh --patch 8): its grid, its blocks' draw
TOKEN_DIM = 32  # a token of PA (tok_vae: 8192 a stack over 256 tokens)
ARMS = ("T0", "S1")  # of fnd_jepa.ARMS, s = 1
SIZE = 128  # the VAE's stacks
VAE_VAL_SEED = 4311  # the noise of the VAE's validation numbers
USED_KL = 0.01  # nats: a channel whose mean KL is above it is used
PICTURE_STACKS = 4  # the held stacks of recon/<step>.png


class MuEmbed(PatchEmbed):
    """PA's embedding (module docstring): the tokens ``(B, T P, d)`` to
    ``(B, T P, w)``, ``proj`` (``PatchEmbed``'s ``Linear(d, w)`` of a patch
    of 1 x 1 of ``d`` channels: muP's input) plus ``sincos_3d(times, grid,
    w)``."""

    def __init__(self, *, dim_in: int, times: int, grid: int, dim: int) -> None:
        super().__init__(channels=dim_in, patch=1, size=grid, dim=dim)
        self.pos = sincos_3d(times, grid, dim)

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x) + self.pos


def build(
    conf: RunConf,
    *,
    seed: int,
    pred_width: int = PRED_WIDTH,
    pred_blocks: int = PRED_BLOCKS,
) -> JEPAModules:
    """PA of ``conf`` (the anchor's config) on ``conf.device``: ``build_jepa``
    of ``seed`` ($d$ = ``TOKEN_DIM``, the fixed $R$ unused), its encoder's
    embedding replaced by ``MuEmbed`` drawn from ``seed +
    fnd_jepa.EMBED_SEED`` (module docstring)."""
    m, t = conf.model, conf.data.tours
    mods = build_jepa(conf, seed=seed, token_dim=TOKEN_DIM, proj="fixed",
                      pred_width=pred_width, pred_blocks=pred_blocks)  # fmt: skip
    times, grid = t.frames // fnd_jepa.TUBELET, t.size // m.patch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + fnd_jepa.EMBED_SEED)
        embed = MuEmbed(dim_in=TOKEN_DIM, times=times, grid=grid, dim=m.width)
        std = 1 / math.sqrt(TOKEN_DIM)
        nn.init.trunc_normal_(embed.proj.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(embed.proj.bias)
    encoder = mods.encoder
    assert isinstance(encoder, TokenEncoder)  # build_jepa's
    encoder.vit[0].embed = embed.to(torch.device(conf.device))
    return mods


def pa_terms(
    mods: JEPAModules,
    x: Tensor,
    y: Tensor,
    hidden: Tensor,
    *,
    heads: int,
    times: int,
    again: bool = False,
) -> dict[str, Tensor]:
    r"""PA's loss (module docstring) of the input tokens ``x`` ``(B, |Ω|,
    d)`` and their targets ``y`` (the same of a run) under the masks
    ``hidden`` ``(B, |Ω|)`` (True hidden): ``loss``; detached, each stack's
    error ``per`` ``(B,)`` and the predictions ``predictions`` ``(B, |Ω|,
    d)`` (read at the hidden tokens). With ``again`` the encoder's blocks
    are computed again in the backward (``fnd_jepa.encode``)."""
    keep, valid, slot = context_index(hidden)
    context = encode(mods, x, heads, keep, valid, again=again)
    y_hat = complete(mods, context, slot, hidden, times)
    err = (y_hat - y).square().mean(-1)  # (B, |Ω|)
    per = (err * hidden).sum(1) / hidden.sum(1)
    return {"loss": per.mean(), "per": per.detach(), "predictions": y_hat.detach()}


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
    again: bool = False,
) -> dict[str, Tensor]:
    r"""One step's loss (module docstring) of the stacks ``x`` u8 ``(B, 8, 3,
    S, S)`` with the dequantization ``u`` (as ``x``) and the VAE's noise
    ``eps`` ``(B, T, G, G, C)`` under the masks ``hidden`` ``(B, |Ω|)``:
    ``loss`` $= -\mathcal{L} / D + L_{\mathrm{PA}}$, its terms ``elbo``
    ($-\mathcal{L} / D$) and ``pa``; of ``tok_vae.neg_elbo`` ``nll``,
    ``kl``, ``sq`` and ``kl_channels`` (a stack, or summed); detached,
    $\mu$ ``mu`` ``(B, T, G, G, C)`` and merged, PA's ``tokens`` ``(B, |Ω|,
    32)``; of ``pa_terms`` ``per`` and ``predictions`` (``again`` its)."""
    v = tok_vae.neg_elbo(vae, x, u, eps)
    mu = v["mu"].detach()
    y = tok_vae.merge(mu)
    p = pa_terms(mods, y, y, hidden, heads=heads, times=times, again=again)
    elbo = v["loss"] / x[0].numel()
    return {"loss": elbo + p["loss"], "elbo": elbo, "pa": p["loss"],
            "nll": v["nll"], "kl": v["kl"], "sq": v["sq"],
            "kl_channels": v["kl_channels"], "mu": mu, "tokens": y,
            "per": p["per"], "predictions": p["predictions"]}  # fmt: skip


# -- the validation video -------------------------------------------------------


@dataclass(frozen=True)
class PAVal:
    """The validation video's 128 px stacks (module docstring): ``stacks`` u8
    ``(V, 8, 3, S, S)`` and their ``masks`` ``(V, |Ω|)``; ``held`` u8 ``(C,
    8, 3, S, S)``; ``video`` its name."""

    video: str
    stacks: Tensor
    masks: Tensor
    held: Tensor


def pa_val(
    root: Path, data: RunConf, arm: str, *, times: int, grid: int,
    count: int, held: int,
) -> PAVal:  # fmt: skip
    """The ``PAVal`` of the 128 px data at ``root`` (``data`` its config):
    the validation video and ``count`` stacks' last frames and masks drawn as
    ``fnd_val.val_set`` draws them (``fnd_val.VAL_SEED``; $s$ = 1), ``held``
    stacks whose last frames are spread evenly."""
    # fnd_val reads jepa_eval, which imports jepa_iid: imported here
    from exp.vision.fnd_val import VAL_SEED

    t = data.data.tours
    names = [v for v in videos(root) if v != t.held_out]
    video = split_videos(names, DynConf().split_seed)["val"][0]
    reader = U8Reader(root / video)
    span = (t.frames - 1) * t.stride
    back = torch.arange(t.frames - 1, -1, -1) * t.stride
    the = fnd_jepa.ARMS[arm]
    gen = torch.Generator().manual_seed(VAL_SEED)
    spacing = fnd_jepa.draw_spacings(count, the, 1, gen)  # all 1: no draw
    ends = spacing * span + fnd_jepa.uniform_int(len(reader) - spacing * span, gen)
    masks = fnd_jepa.draw_masks(count, times, grid, the.timed, gen)[0]
    last = torch.linspace(span, len(reader) - 1, held).round().long()
    return PAVal(
        video,
        torch.stack([reader[e - back] for e in ends]),
        masks,
        torch.stack([reader[e - back] for e in last]),
    )


@torch.no_grad()
def val_rows(
    vae: TubeletVAE, mods: JEPAModules, val: PAVal, *, heads: int, times: int
) -> dict[str, Any]:
    """The numbers of ``val`` (module docstring), ``fnd_jepa.EVAL_BATCH``
    stacks at a time."""
    dev = vae.log_sigma.device
    gen = torch.Generator().manual_seed(VAE_VAL_SEED)
    c = vae.shape.channels
    sums = torch.zeros(4, dtype=torch.float64)
    kl_c = torch.zeros(c, dtype=torch.float64)
    per, sq, ys = [], [], []
    count = 0
    for i in range(0, len(val.stacks), fnd_jepa.EVAL_BATCH):
        x = val.stacks[i : i + fnd_jepa.EVAL_BATCH].to(dev)
        hidden = val.masks[i : i + fnd_jepa.EVAL_BATCH].to(dev)
        g = x.shape[-1] // vae.shape.patch
        u = torch.rand(x.shape, generator=gen).to(dev)
        eps = torch.randn(len(x), x.shape[1] // TUBELET, g, g, c, generator=gen).to(dev)
        out = joint_terms(vae, mods, x, u, eps, hidden, heads=heads, times=times)
        y = out["tokens"]
        n = len(x)
        mse = (vae.decode(out["mu"]) - (x.float() + 0.5) / 256).square().mean()
        row = [out["nll"] + out["kl"], out["nll"], out["kl"], mse]
        sums += torch.stack([v.double().cpu() * n for v in row])
        kl_c += out["kl_channels"].double().cpu()
        count += n * (x.shape[1] // TUBELET) * g * g
        per.append(out["per"])
        ys.append(y.double())
        sq.append(((out["predictions"] - y).square().sum(-1) * hidden).double())
    means = (sums / len(val.stacks)).tolist()
    kl_per = (kl_c / count).tolist()
    y_all = torch.cat(ys)  # (V, |Ω|, d)
    dev2 = (y_all - y_all.mean(0)).square().sum(-1) * val.masks.to(dev)
    pooled = []
    for chunk in val.held.split(fnd_jepa.EVAL_BATCH):
        h = encode(mods, tok_vae.tokens(vae, chunk.to(dev)), heads)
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


def _optimizer(
    vae: TubeletVAE, mods: JEPAModules, conf: RunConf, lr: float
) -> torch.optim.AdamW:
    """One AdamW without weight decay of the VAE and PA, a group per rate
    multiplier (muP's of PA, 1 of the VAE)."""
    mult = jepa_mup_lr(mods, conf.model.width) if conf.model.param == "mup" else {}
    by: dict[float, list[nn.Parameter]] = {}
    for p in [*vae.parameters(), *mods.parameters()]:
        by.setdefault(mult.get(p, 1.0), []).append(p)
    groups = [{"params": ps, "lr": lr * m, "mult": m} for m, ps in by.items()]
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
        ValueError: ``arm`` is not of ``ARMS``.
        FloatingPointError: A mean of ``train.jsonl`` is not finite.
    """
    # fnd_val reads jepa_eval, which imports jepa_iid: imported here
    from exp.vision.fnd_val import HELD_COUNT, VAL_COUNT

    if arm not in ARMS:
        raise ValueError(f"arm is one of {list(ARMS)}, not {arm!r}")
    dev = torch.device(conf.device)
    t, m = conf.data.tours, conf.model
    times, grid = t.frames // fnd_jepa.TUBELET, t.size // m.patch
    heads, seed, stamps = m.head_count, conf.seed, ckpt_steps(steps)
    data = hires_conf(to_dict(conf), hires_data, conf.device)
    val = pa_val(root, data, arm, times=times, grid=grid,
                 count=VAL_COUNT if val_count is None else val_count,
                 held=HELD_COUNT if held_count is None else held_count)  # fmt: skip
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
        "steps": steps,
        "batch": batch,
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
        "determinism": configure_determinism(conf.device),
    }
    prov = of_diagnosis({})
    settings["provenance"] = {k: v for k, v in prov.items() if k != "settings"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(to_dict(conf), sort_keys=False))
    (out / "pa.json").write_text(json.dumps(settings, indent=1))
    vae = tok_vae.build(shape, seed=seed, device=conf.device, width=vae_width)
    mods = build(conf, seed=seed, pred_width=pred_width, pred_blocks=pred_blocks)
    opt = _optimizer(vae, mods, conf, lr)
    vae_params, pa_params = list(vae.parameters()), mods.parameters()
    units = Units(data, root, "all", seed=seed + DRAW_SEED)
    mask_gen = torch.Generator().manual_seed(seed + MASK_SEED)
    noise = torch.Generator(device=dev).manual_seed(seed + NOISE_SEED)
    timed = fnd_jepa.ARMS[arm].timed
    g = SIZE // shape.patch

    def draw() -> tuple[Tensor, Tensor]:
        """The next batch: the 128 px stacks and their masks."""
        x = units.draw(batch)
        return x, fnd_jepa.draw_masks(batch, times, grid, timed, mask_gen)[0]

    start = time.monotonic()
    val_log = (out / "val.jsonl").open("w")
    (out / "recon").mkdir(exist_ok=True)

    def save(step: int) -> None:
        frame = step * batch
        ckpt.save_eval(out, program="pa", group="iid",
                       t=round(frame * conf.time.frame, 6), frame=frame,
                       modules={"vae": vae, **mods.modules()})  # fmt: skip
        row = val_rows(vae, mods, val, heads=heads, times=times)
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
            x, hidden = nxt.result()
            wait += time.monotonic() - t0
            nxt = pool.submit(draw)
            x, hidden = x.to(dev, non_blocking=True), hidden.to(dev)
            u = torch.rand(x.shape, generator=noise, device=dev)
            eps = torch.randn(len(x), x.shape[1] // TUBELET, g, g, shape.channels,
                              generator=noise, device=dev)  # fmt: skip
            rate = lr_at(step, lr=lr, warmup=warmup, steps=steps)
            for group in opt.param_groups:
                group["lr"] = rate * group["mult"]
            terms = joint_terms(vae, mods, x, u, eps, hidden, heads=heads, times=times,
                                again=checkpoint_blocks)  # fmt: skip
            opt.zero_grad(set_to_none=True)
            terms["loss"].backward()
            norms = [_grad_norm(vae_params), _grad_norm(pa_params)]
            opt.step()
            row = [terms[k].detach() for k in keys[:6]]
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
    v, p = settings["vae"], settings["predictor"]
    vae = TubeletVAE(Shape(**v["shape"]), v["width"])
    mods = build(conf, seed=conf.seed, pred_width=p["width"], pred_blocks=p["blocks"])
    ckpt.load_eval(path, {"vae": vae, **mods.modules()})
    return conf, settings, vae.to(device).eval(), mods


def _check_size(x: Tensor) -> None:
    if x.shape[-1] != SIZE:
        raise ValueError(
            f"the VAE reads stacks of {SIZE} px, not {x.shape[-1]}: "
            "fnd_dyn encode --hires-data <the 128 px data_version>"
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
    conf, _, vae, mods = load(Path(pa_path), device)
    if vae_path:
        vae = load(Path(vae_path), device)[2]
    heads = conf.model.head_count

    @torch.no_grad()
    def fn(x: Tensor) -> Tensor:
        _check_size(x)
        out = [
            encode(mods, tok_vae.tokens(vae, c.to(device)), heads).flatten(1)
            for c in x.split(fnd_jepa.EVAL_BATCH)
        ]
        return torch.cat(out).float()

    return fn


def vae_fn(arg: str, device: str) -> Callable[[Tensor], Tensor]:
    """``fnd_dyn``'s factory of the code ``vae`` (``--places ... --pca
    --hires-data``): the map from the 128 px stacks u8 ``(B, 8, 3, S, S)``
    to the tokens of the checkpoint ``arg``'s VAE (``tok_vae.tokens``: $\\mu$,
    of ``t8c8`` merged 2 x 2) flattened ``(B, 8192)`` float32,
    ``fnd_jepa.EVAL_BATCH`` at a time.

    Raises:
        ValueError: (of a call) The stacks are not of ``SIZE`` px.
    """
    _, _, vae, _ = load(Path(arg), device)

    def fn(x: Tensor) -> Tensor:
        _check_size(x)
        out = [tok_vae.tokens(vae, c.to(device)).flatten(1)
               for c in x.split(fnd_jepa.EVAL_BATCH)]  # fmt: skip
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
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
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
          checkpoint_blocks=a.checkpoint_blocks)  # fmt: skip
    return a.out


if __name__ == "__main__":
    main()
