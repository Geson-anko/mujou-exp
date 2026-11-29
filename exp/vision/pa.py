r"""The second level of the VAE -> PA stage (``plans/vae-pa.md`` 2.3, 2.4,
9.4; P2): the predictive architecture (PA) that completes the hidden tokens
of a frozen VAE's latent space, no SIGReg, no EMA.

**The input.** A stack's 256 tokens x 32 (``tok_vae``: the VAE's $\mu$,
standardized by the cache's fixed statistics, of ``t8c8`` each 2 x 2
merged), time-major on the grid of 4 times x 8 x 8 positions. Learning reads
them from the cache (``tok_vae.write_cache``), so neither the 128 px frames
nor the VAE bind it; the VAE takes no gradient (its $\mu$ enters as data).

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

**The loss** (``pa_terms``): $L = \frac1B \sum_b \frac{1}{|U_b|}
\sum_{\omega \in U_b} \frac{1}{32} \lVert \hat y_{b,\omega} - y_{b,\omega}
\rVert^2$, $y$ the standardized tokens (the input's own: the targets are
the data), $U_b$ the hidden positions; the visible targets take no part.

**The masks** are the foundation's multi-block (``fnd_jepa.draw_masks``:
the first half of a batch short, the rest long) of the arm ``T0`` (every
block over every time) or ``S1`` (the blocks' lengths drawn), $s$ = 1.

**A run** (``train``): AdamW (0.9, 0.999), no weight decay, muP's rates
(``jepa.jepa_mup_lr``), the warmup and cosine of ``iid.lr_at``, batches of
stacks drawn i.i.d. (``MuStacks``: the last frame uniform over every frame
of the training videos, drawn again until the stack fits in its video:
``iid.Units.draw``'s law), the checkpoints of ``jepa_iid.ckpt_steps`` (0,
1000, 2000, 4000, 6000 of 6000 steps). ``val.jsonl`` at each checkpoint, of
the validation video's stacks and masks of ``fnd_val`` (the same places and
masks as the rebuild's, ``VAL_SEED``): ``val_pred`` (the loss),
``val_rel`` ($\sum \lVert \hat y - y \rVert^2 / \sum \lVert y - \bar
y_\omega \rVert^2$ over the hidden tokens, $\bar y_\omega$ token
$\omega$'s mean over the stacks; ``recipe.val_rows``'s) and ``rank``
(``metrics.effective_rank`` of the encoder's mean token over its
``HELD_COUNT`` stacks whose last frames are spread evenly).

**The code of a checkpoint** (``h_fn``; ``recipe.h_fn``'s role): the 128
px stacks -> the VAE's tokens (``tok_vae.vae_tokens`` of the run's cache)
-> the encoder of every token, no mask, flattened ``(B, 256 w)``;
``fnd_dyn encode --places <name> exp.vision.pa:h_fn <ckpt> --pca
--hires-data <dv>``::

    python -m exp.vision.pa --cache <cache> --arm S1 --lr 1e-4 --steps 6000 \
        --out runs/vae-pa/pa-t16c32-S1-lr1e-4 [--seed 0] [--batch 128]
"""

import argparse
import json
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, override

import torch
import yaml
from torch import Tensor, nn

from exp.lib import ckpt
from exp.lib.metrics import effective_rank
from exp.lib.provenance import configure_determinism, of_diagnosis
from exp.vision import fnd_jepa, tok_vae
from exp.vision.compose import from_dict, to_dict
from exp.vision.dyn_eval import DynConf, split_videos
from exp.vision.fnd_jepa import complete, context_index, encode
from exp.vision.iid import DRAW_SEED, lr_at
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

__all__ = [
    "ARMS",
    "PATCH",
    "TOKEN_DIM",
    "MuEmbed",
    "MuStacks",
    "PAVal",
    "build",
    "h_fn",
    "load",
    "main",
    "pa_terms",
    "pa_val",
    "train",
    "val_rows",
]

PATCH = 8  # the anchor's patch (job_recipe.sh --patch 8): its grid, its blocks' draw
TOKEN_DIM = 32  # a token of PA (tok_vae: 8192 a stack over 256 tokens)
ARMS = ("T0", "S1")  # of fnd_jepa.ARMS, s = 1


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
    mods: JEPAModules, x: Tensor, y: Tensor, hidden: Tensor, *, heads: int, times: int
) -> dict[str, Tensor]:
    r"""The loss (module docstring) of the input tokens ``x`` ``(B, |Ω|,
    d)`` and their targets ``y`` (the same of a run) under the masks
    ``hidden`` ``(B, |Ω|)`` (True hidden): ``loss``; detached, each stack's
    error ``per`` ``(B,)`` and the predictions ``predictions`` ``(B, |Ω|,
    d)`` (read at the hidden tokens)."""
    keep, valid, slot = context_index(hidden)
    context = encode(mods, x, heads, keep, valid)
    y_hat = complete(mods, context, slot, hidden, times)
    err = (y_hat - y).square().mean(-1)  # (B, |Ω|)
    per = (err * hidden).sum(1) / hidden.sum(1)
    return {"loss": per.mean(), "per": per.detach(), "predictions": y_hat.detach()}


# -- the stacks of the cache ----------------------------------------------------


class MuStacks:
    """The stacks of the cached $\\mu$ of the videos ``mus`` (each ``(F - 1,
    G, G, C)``, ``tok_vae.cache_video``) of ``frames`` frames: ``draw`` the
    pairs i.i.d. (module docstring), ``at`` those of chosen places, and
    ``tokens`` PA's tokens of pairs (``std``, ``tok_vae.merge``)."""

    def __init__(self, mus: dict[str, Tensor], std: tok_vae.Standardizer,
                 frames: int, seed: int) -> None:  # fmt: skip
        self.names = list(mus)
        self._mu = torch.cat([mus[v] for v in self.names])  # (sum(F - 1), G, G, C)
        self.lengths = [len(mus[v]) + 1 for v in self.names]  # F of each video
        pairs = torch.tensor([0, *(n - 1 for n in self.lengths)])
        self._pair0 = pairs.cumsum(0)[:-1]  # each video's first pair
        self._firsts = torch.tensor([0, *self.lengths]).cumsum(0)  # (videos + 1,)
        self._count = int(self._firsts[-1])  # every frame of the videos
        self._span, self._frames = frames - 1, frames
        self._std = std
        self._gen = torch.Generator().manual_seed(seed)

    def at(self, video: int, ends: Tensor) -> Tensor:
        """The cached $\\mu$ ``(B, T, G, G, C)`` of the stacks of the video
        ``video`` (an index of ``names``) ending at the frames ``ends``
        ``(B,)``."""
        first = self._pair0[video] + ends - self._span
        return self._mu[tok_vae.stack_pairs(first, self._frames)]

    def draw(self, b: int) -> Tensor:
        """The cached $\\mu$ ``(b, T, G, G, C)`` of ``b`` stacks drawn
        uniformly (module docstring)."""
        out: list[Tensor] = []
        while len(out) < b:
            u = int(torch.randint(self._count, (1,), generator=self._gen))
            v = int(torch.searchsorted(self._firsts, torch.tensor(u), right=True)) - 1
            local = u - int(self._firsts[v])
            if local - self._span >= 0:
                out.append(self.at(v, torch.tensor([local]))[0])
        return torch.stack(out)

    def tokens(self, mu: Tensor) -> Tensor:
        """PA's tokens ``(B, |Ω|, d)`` float32 of the cached $\\mu$ ``mu``
        ``(B, T, G, G, C)`` (on its device)."""
        return tok_vae.merge(self._std(mu))


@dataclass(frozen=True)
class PAVal:
    """The validation video's stacks (module docstring): ``mu`` the cached
    $\\mu$ ``(V, T, G, G, C)`` and their ``masks`` ``(V, |Ω|)``; ``held``
    ``(C, T, G, G, C)``; ``video`` its name."""

    video: str
    mu: Tensor
    masks: Tensor
    held: Tensor


def pa_val(stacks: MuStacks, arm: str, *, times: int, grid: int) -> PAVal:
    """The ``PAVal`` of the cache's stacks: the validation video and its
    stacks' last frames and masks drawn as ``fnd_val.val_set`` draws them
    (``VAL_SEED``; ``VAL_COUNT`` stacks, ``HELD_COUNT`` held), $s$ = 1."""
    # fnd_val reads jepa_eval, which imports jepa_iid: imported here
    from exp.vision.fnd_val import HELD_COUNT, VAL_COUNT, VAL_SEED

    video = split_videos(stacks.names, DynConf().split_seed)["val"][0]
    i = stacks.names.index(video)
    n, span = stacks.lengths[i], times * fnd_jepa.TUBELET - 1
    the = fnd_jepa.ARMS[arm]
    gen = torch.Generator().manual_seed(VAL_SEED)
    spacing = fnd_jepa.draw_spacings(VAL_COUNT, the, 1, gen)  # all 1: no draw
    ends = spacing * span + fnd_jepa.uniform_int(n - spacing * span, gen)
    masks = fnd_jepa.draw_masks(VAL_COUNT, times, grid, the.timed, gen)[0]
    last = torch.linspace(span, n - 1, HELD_COUNT).round().long()
    return PAVal(video, stacks.at(i, ends), masks, stacks.at(i, last))


@torch.no_grad()
def val_rows(
    mods: JEPAModules, stacks: MuStacks, val: PAVal, *, heads: int, times: int
) -> dict[str, float]:
    """``val_pred``, ``val_rel`` and ``rank`` of ``val`` (module
    docstring)."""
    dev = mods.parameters()[0].device
    per, sq, ys = [], [], []
    for i in range(0, len(val.mu), fnd_jepa.EVAL_BATCH):
        y = stacks.tokens(val.mu[i : i + fnd_jepa.EVAL_BATCH].to(dev))
        hidden = val.masks[i : i + fnd_jepa.EVAL_BATCH].to(dev)
        out = pa_terms(mods, y, y, hidden, heads=heads, times=times)
        per.append(out["per"])
        ys.append(y.double())
        sq.append(((out["predictions"] - y).square().sum(-1) * hidden).double())
    y_all = torch.cat(ys)  # (V, |Ω|, d)
    hidden = val.masks.to(dev)
    dev2 = (y_all - y_all.mean(0)).square().sum(-1) * hidden
    pooled = []
    for chunk in val.held.split(fnd_jepa.EVAL_BATCH):
        h = encode(mods, stacks.tokens(chunk.to(dev)), heads)
        pooled.append(h.mean(1).double())
    return {
        "val_pred": float(torch.cat(per).mean()),
        "val_rel": float(torch.cat(sq).sum() / dev2.sum()),
        "rank": float(effective_rank(torch.cat(pooled))),
    }


# -- a run ----------------------------------------------------------------------


def _optimizer(mods: JEPAModules, conf: RunConf, lr: float) -> torch.optim.AdamW:
    """AdamW without weight decay, a group per muP rate multiplier."""
    mult = jepa_mup_lr(mods, conf.model.width) if conf.model.param == "mup" else {}
    by: dict[float, list[nn.Parameter]] = {}
    for p in mods.parameters():
        by.setdefault(mult.get(p, 1.0), []).append(p)
    groups = [{"params": ps, "lr": lr * m, "mult": m} for m, ps in by.items()]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=0.0)


def train(
    conf: RunConf,
    out: Path,
    *,
    cache: Path,
    arm: str,
    lr: float,
    steps: int,
    batch: int,
    warmup: int,
    log_every: int = 100,
    pred_width: int = PRED_WIDTH,
    pred_blocks: int = PRED_BLOCKS,
) -> None:
    """Learn PA (module docstring) of the cache ``cache`` into ``out``
    (``config.yaml``, ``pa.json``, ``train.jsonl``, ``val.jsonl`` and
    ``ckpt/``).

    Raises:
        ValueError: ``arm`` is not of ``ARMS``.
        FloatingPointError: A mean of ``train.jsonl`` is not finite.
    """
    if arm not in ARMS:
        raise ValueError(f"arm is one of {list(ARMS)}, not {arm!r}")
    dev = torch.device(conf.device)
    t, m = conf.data.tours, conf.model
    times, grid = t.frames // fnd_jepa.TUBELET, t.size // m.patch
    heads, seed, stamps = m.head_count, conf.seed, ckpt_steps(steps)
    mus, stats = tok_vae.load_cache(cache)
    std = tok_vae.Standardizer(stats["mean"], stats["std"])
    stacks = MuStacks(mus, std, t.frames, seed + DRAW_SEED)
    val = pa_val(stacks, arm, times=times, grid=grid)
    settings: dict[str, Any] = {
        "arm": arm,
        "cache": str(cache.resolve()),
        "vae": stats["ckpt"],
        "shape": stats["shape"],
        "hires_data": stats["data_version"],
        "times": times,
        "grid": grid,
        "token_dim": TOKEN_DIM,
        "predictor": {"width": pred_width, "blocks": pred_blocks},
        "lr": lr,
        "steps": steps,
        "batch": batch,
        "warmup": warmup,
        "ckpt_steps": stamps,
        "optimizer": "adamw(betas=(0.9, 0.999), eps=1e-8, weight_decay=0), muP",
        "seeds": {"init": seed, "draw": seed + DRAW_SEED, "mask": seed + MASK_SEED},
        "val": {"video": val.video, "count": len(val.mu), "held": len(val.held)},
        "determinism": configure_determinism(conf.device),
    }
    prov = of_diagnosis({})
    settings["provenance"] = {k: v for k, v in prov.items() if k != "settings"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(to_dict(conf), sort_keys=False))
    (out / "pa.json").write_text(json.dumps(settings, indent=1))
    mods = build(conf, seed=seed, pred_width=pred_width, pred_blocks=pred_blocks)
    opt = _optimizer(mods, conf, lr)
    params = mods.parameters()
    mask_gen = torch.Generator().manual_seed(seed + MASK_SEED)
    timed = fnd_jepa.ARMS[arm].timed

    def draw() -> tuple[Tensor, Tensor]:
        """The next batch: the stacks' cached $\\mu$ and their masks."""
        mu = stacks.draw(batch)
        return mu, fnd_jepa.draw_masks(batch, times, grid, timed, mask_gen)[0]

    start = time.monotonic()
    val_log = (out / "val.jsonl").open("w")

    def save(step: int) -> None:
        frame = step * batch
        ckpt.save_eval(out, program="pa", group="iid",
                       t=round(frame * conf.time.frame, 6), frame=frame,
                       modules=mods.modules())  # fmt: skip
        row = val_rows(mods, stacks, val, heads=heads, times=times)
        val_log.write(
            json.dumps({"step": step, **row, "sec": time.monotonic() - start}) + "\n"
        )
        val_log.flush()

    keys = ("loss", "grad_norm", "hidden")
    acc = torch.zeros(len(keys), dtype=torch.float64, device=dev)
    n = 0
    log = (out / "train.jsonl").open("w")
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(draw)
        for step in range(steps):
            if step in stamps:
                save(step)
            mu, hidden = nxt.result()
            nxt = pool.submit(draw)
            y = stacks.tokens(mu.to(dev, non_blocking=True))
            hidden = hidden.to(dev)
            rate = lr_at(step, lr=lr, warmup=warmup, steps=steps)
            for g in opt.param_groups:
                g["lr"] = rate * g["mult"]
            out_t = pa_terms(mods, y, y, hidden, heads=heads, times=times)
            opt.zero_grad(set_to_none=True)
            out_t["loss"].backward()
            norm = torch.nn.utils.clip_grad_norm_(params, math.inf)
            opt.step()
            row = [out_t["loss"].detach(), norm.detach(), hidden.float().mean()]
            acc += torch.stack([v.double() for v in row])
            n += 1
            if (step + 1) % log_every == 0 or step + 1 == steps:
                means = (acc / n).tolist()
                if not all(map(math.isfinite, means)):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                rec = {"step": step + 1, **dict(zip(keys, means, strict=True))}
                rec |= {"lr": rate, "sec": time.monotonic() - start}
                if dev.type == "cuda":
                    rec["max_mem"] = torch.cuda.max_memory_allocated(dev) / 2**30
                log.write(json.dumps(rec) + "\n")
                log.flush()
                acc.zero_()
                n = 0
    save(steps)
    log.close()
    val_log.close()


def load(path: Path, device: str) -> tuple[RunConf, dict[str, Any], JEPAModules]:
    """The run's config (on ``device``), its ``pa.json`` and PA at the
    checkpoint ``path`` (``<run>/ckpt/<t>.pt``)."""
    run = path.parent.parent
    d = yaml.safe_load((run / "config.yaml").read_text())
    d["device"] = device
    conf = from_dict(d)
    settings = json.loads((run / "pa.json").read_text())
    p = settings["predictor"]
    mods = build(conf, seed=conf.seed, pred_width=p["width"], pred_blocks=p["blocks"])
    ckpt.load_eval(path, mods.modules())
    return conf, settings, mods


def h_fn(arg: str, device: str) -> Callable[[Tensor], Tensor]:
    r"""``fnd_dyn``'s factory of a code (``--places ... --pca --hires-data``):
    the map from the 128 px stacks u8 ``(B, 8, 3, S, S)`` to the encoder's
    every token $\mathrm{vec}(h)$ ``(B, |Ω| w)`` float32 of the checkpoint
    ``arg``, its tokens of the run's cache's VAE (``tok_vae.vae_tokens``),
    ``EVAL_BATCH`` at a time, no gradient.

    Raises:
        ValueError: (of a call) The stacks are not of the VAE's size.
    """
    conf, settings, mods = load(Path(arg), device)
    vae, std, size = tok_vae.load_code(Path(settings["cache"]), device)
    heads = conf.model.head_count

    @torch.no_grad()
    def fn(x: Tensor) -> Tensor:
        if x.shape[-1] != size:
            raise ValueError(
                f"PA's VAE reads stacks of {size} px, not {x.shape[-1]}: "
                "fnd_dyn encode --hires-data <the 128 px data_version>"
            )
        out = [
            encode(mods, tok_vae.vae_tokens(vae, std, c.to(device)), heads).flatten(1)
            for c in x.split(fnd_jepa.EVAL_BATCH)
        ]
        return torch.cat(out).float()

    return fn


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--cache", type=Path, required=True, help="tok_vae cache's dir")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--pred-width", type=int, default=PRED_WIDTH)
    ap.add_argument("--pred-blocks", type=int, default=PRED_BLOCKS)
    ap.add_argument("--config", type=Path, help="a config.yaml (default: v16_config)")
    ap.add_argument("--patch", type=int, default=PATCH)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    d = v16_config() if a.config is None else yaml.safe_load(a.config.read_text())
    d["device"] = a.device
    d["model"]["patch"] = a.patch
    d["seed"] = a.seed
    train(from_dict(d), a.out, cache=a.cache, arm=a.arm, lr=a.lr, steps=a.steps,
          batch=a.batch, warmup=a.warmup, log_every=a.log_every,
          pred_width=a.pred_width, pred_blocks=a.pred_blocks)  # fmt: skip


if __name__ == "__main__":
    main()
