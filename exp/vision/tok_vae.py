r"""The first level of the VAE -> PA stage (``plans/vae-pa.md`` 2.2, 8, 9.3;
P1): a VAE of tubelets that compresses space only, each token a function of
its own tubelet's pixels.

**The shapes** (``SHAPES``): ``t16c32`` maps a tubelet of 2 frames x 16 x 16
pixels (3 channels) to a token of 32 channels, the grid of a 128 px stack of
8 frames 4 times x 8 x 8; ``t8c8`` maps 2 x 8 x 8 to 8 channels, the grid 4
x 16 x 16. Both keep 8192 numbers of the stack's 393216 (1/48).

**Closed in its tubelet** (2.4's leak): the stacks ``(B, n, 3, S, S)`` are
cut into tubelets (``to_tubelets``: frames $2j, 2j + 1$ x the square of row
$r$, column $c$, time-major $\omega = j G^2 + r G + c$, as
``fnd_jepa``'s grid), each one image of 6 channels (the 2 frames' RGB) in
the batch's axis, so the encoder (convs, then a ``Linear`` to $(\mu, \ln
s^2)$) and the decoder (a ``Linear``, then transposed convs) see one
tubelet: by construction a token is a function of its tubelet alone, and the
pixels decoded of a token of it alone. No normalization over the batch
(it would mix the tubelets).

**The ELBO** (``neg_elbo``; V16's, ``iid.neg_elbo``): of a stack, $-\log
N(y; \hat y, \sigma^2 I) + \mathrm{KL}(q \Vert N(0, I))$, $y = (x + u) / 256$
(``elbo.dequantize``), $z = \mu + e^{\ell/2} \odot \varepsilon$, one learned
scalar $\ln \sigma$ from $\frac12 \ln$ ``SIGMA0_SQ`` (V16's), summed over the
stack's values and latents, the mean over the stacks. BP, AdamW without
weight decay, the warmup and cosine of ``iid.lr_at``, stacks drawn i.i.d.
by ``iid.Units`` (``"all"``: every frame of every training video, Zurich
held out) of the 128 px data (``hi128.hires_conf``).

**The validation video** (``val.jsonl`` at ``--val-every`` steps and the
last; the dyn/copy validation video of ``dyn_eval.split_videos``, as the
rebuild's): its ``VAL_COUNT`` stacks whose last frames are spread evenly,
the noise of ``VAL_SEED``: ``val_loss`` (the negative ELBO a stack, nats),
``val_nll``, ``val_kl``, ``val_mse`` (the mean over the values of $(\hat
y(\mu) - (x + \frac12) / 256)^2$, the decoding of $\mu$ against the mean of
$y$), ``kl_channels`` (each channel's KL, its mean over the stacks and
tokens) and ``used`` (those above ``USED_KL`` = 0.01 nat); and
``recon/<step>.png``: ``PICTURE_STACKS`` stacks, each a row of its frames
and a row of their decoding from $\mu$.

**The cache** (``write_cache``; 4's P2): of the frozen VAE, $\mu$ of every
pair of frames $(g, g + 1)$ of every training video, fp16 ``(F - 1, G, G,
C)`` (``<cache>/<video>.pt``): the stack of first frame $\tau$ has the
tokens of the pairs $\tau, \tau + 2, \tau + 4, \tau + 6$ (``stack_pairs``).
``<cache>/stats.pt``: the checkpoint, the shape, the data, and each
channel's mean and standard deviation over every cached $\mu$ (float64, the
population's), fixed from then on.

**The tokens** (``Standardizer``, ``merge``): $\mu$ (rounded to fp16, the
cache's precision) less its channel's mean over its standard deviation, then
of ``t8c8`` each 2 x 2 of the 16 x 16 grid merged into one token of 32
(channel $(2 a + b) C + c$ of the square's row $a$, column $b$): 256 tokens
x 32 of both shapes, PA's input. ``mu_fn`` is ``fnd_dyn``'s code ``vae``
(``--places vae exp.vision.tok_vae:mu_fn <cache> --pca --hires-data
<dv>``): the 128 px stacks to those tokens, flattened ``(B, 8192)``::

    python -m exp.vision.tok_vae train --hires-data <dv> --shape t16c32 --lr 3e-4 \
        --steps 20000 --out runs/vae-pa/vae-t16c32-lr3e-4 [--batch 32] [--seed 0]
    python -m exp.vision.tok_vae cache --ckpt <run>/ckpt/<t>.pt --out <cache>
"""

import argparse
import json
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import Tensor, nn

from exp.lib import ckpt
from exp.lib.elbo import dequantize, gauss_kl, gauss_nll
from exp.lib.png import tile, write_png
from exp.lib.provenance import configure_determinism, of_diagnosis
from exp.lib.tours.stacks import tours_root
from exp.lib.tours.walking_tours import videos
from exp.lib.video_io import U8Reader
from exp.vision.compose import to_dict
from exp.vision.dyn_eval import DynConf, split_videos
from exp.vision.hi128 import hires_conf
from exp.vision.iid import DRAW_SEED, NOISE_SEED, Units, lr_at
from exp.vision.jepa_iid import v16_config

__all__ = [
    "PA_GRID",
    "SHAPES",
    "SIGMA0_SQ",
    "TUBELET",
    "Shape",
    "Standardizer",
    "TubeletVAE",
    "build",
    "cache_video",
    "fit_stats",
    "from_tubelets",
    "load",
    "load_cache",
    "load_code",
    "main",
    "merge",
    "mu_fn",
    "neg_elbo",
    "picture",
    "split",
    "stack_pairs",
    "to_tubelets",
    "train",
    "vae_tokens",
    "val_rows",
    "write_cache",
]

TUBELET = 2  # frames of a tubelet
PA_GRID = 8  # PA's grid of positions (8 x 8 a time)
WIDTH = 64  # the convs' channels at the tubelet's size (twice that below it)
SIGMA0_SQ = 0.0743  # V16's sigma^2 at the start (ModelConf.sigma0_sq)
SIZE = 128  # the stacks' size
VAL_SEED = 4311  # the validation stacks' noise
VAL_COUNT = 256  # the validation stacks
PICTURE_STACKS = 4  # the stacks of recon/<step>.png
USED_KL = 0.01  # nats: a channel whose mean KL is above it is used
EVAL_BATCH = 32  # stacks a time through the VAE
CACHE_BATCH = 512  # pairs of frames a time through the VAE


@dataclass(frozen=True)
class Shape:
    """A tubelet of ``TUBELET`` frames x ``patch`` x ``patch`` pixels to a
    token of ``channels``."""

    name: str
    patch: int
    channels: int


SHAPES = {"t16c32": Shape("t16c32", 16, 32), "t8c8": Shape("t8c8", 8, 8)}


# -- tubelets -------------------------------------------------------------------


def to_tubelets(x: Tensor, patch: int) -> Tensor:
    """The stacks ``x`` ``(B, n, 3, S, S)`` as their tubelets ``(B T G G, 6,
    p, p)`` (module docstring; $T = n / 2$, $G = S / p$), the channel $3 f +
    c$ of the tubelet's frame $f$."""
    b, n, c, s, _ = x.shape
    t, g = n // TUBELET, s // patch
    x = x.reshape(b, t, TUBELET, c, g, patch, g, patch).permute(0, 1, 4, 6, 2, 3, 5, 7)
    return x.reshape(b * t * g * g, TUBELET * c, patch, patch)


def from_tubelets(tubes: Tensor, b: int, times: int, grid: int) -> Tensor:
    """The inverse of ``to_tubelets``: the tubelets ``(B T G G, 6, p, p)`` as
    the stacks ``(B, 2 T, 3, G p, G p)``."""
    p = tubes.shape[-1]
    x = tubes.reshape(b, times, grid, grid, TUBELET, 3, p, p).permute(
        0, 1, 4, 5, 2, 6, 3, 7
    )
    return x.reshape(b, times * TUBELET, 3, grid * p, grid * p)


def merge(tokens: Tensor) -> Tensor:
    """The tokens ``(B, T, G, G, C)`` as PA's ``(B, T 8 8, f^2 C)``, $f = G
    / 8$: each $f \\times f$ square of the grid one token, channel $(f a +
    b) C + c$ of its row $a$, column $b$; time-major."""
    b, t, g, _, c = tokens.shape
    f = g // PA_GRID
    x = tokens.reshape(b, t, PA_GRID, f, PA_GRID, f, c).permute(0, 1, 2, 4, 3, 5, 6)
    return x.reshape(b, t * PA_GRID * PA_GRID, f * f * c)


def split(tokens: Tensor, channels: int) -> Tensor:
    """The inverse of ``merge``: PA's tokens ``(B, T 8 8, f^2 C)`` of
    ``channels`` $C$ as ``(B, T, G, G, C)``."""
    b, n, d = tokens.shape
    f = math.isqrt(d // channels)
    t = n // (PA_GRID * PA_GRID)
    x = tokens.reshape(b, t, PA_GRID, PA_GRID, f, f, channels).permute(
        0, 1, 2, 4, 3, 5, 6
    )
    return x.reshape(b, t, PA_GRID * f, PA_GRID * f, channels)


# -- the VAE --------------------------------------------------------------------


class TubeletVAE(nn.Module):
    """The VAE of ``shape`` (module docstring): ``encoder`` (a tubelet ``(N,
    6, p, p)`` to $(\\mu, \\ln s^2)$ ``(N, 2C)``), ``decoder`` ($z$ ``(N,
    C)`` to $\\hat y$ ``(N, 6, p, p)``) and ``log_sigma``. ``width``
    channels at the tubelet's size, twice that at each halving down to 4 x
    4."""

    def __init__(self, shape: Shape, width: int = WIDTH) -> None:
        super().__init__()
        self.shape = shape
        p, c = shape.patch, shape.channels
        downs = int(math.log2(p // 4))
        if 4 * 2**downs != p:
            raise ValueError(f"a tubelet of {p} px does not halve to 4")
        chans = 6
        enc: list[nn.Module] = [nn.Conv2d(chans, width, 3, 1, 1), nn.GELU()]
        chans = width
        for _ in range(downs):
            enc += [nn.Conv2d(chans, 2 * width, 4, 2, 1), nn.GELU()]
            chans = 2 * width
        enc += [nn.Flatten(), nn.Linear(chans * 16, 2 * c)]
        self.encoder = nn.Sequential(*enc)
        dec: list[nn.Module] = [
            nn.Linear(c, chans * 16),
            nn.Unflatten(1, (chans, 4, 4)),
        ]
        for i in range(downs):
            nxt = width if i == downs - 1 else 2 * width
            dec += [nn.GELU(), nn.ConvTranspose2d(chans, nxt, 4, 2, 1)]
            chans = nxt
        dec += [nn.GELU(), nn.Conv2d(chans, 6, 3, 1, 1)]
        self.decoder = nn.Sequential(*dec)
        self.log_sigma = nn.Parameter(torch.tensor(0.5 * math.log(SIGMA0_SQ)))

    def posterior(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """$\\mu$ and $\\ell = \\ln s^2$ ``(B, T, G, G, C)`` of the stacks
        ``x`` ``(B, n, 3, S, S)`` (u8 read as $x / 255$, or floats in [0,
        1])."""
        b, n, _, s, _ = x.shape
        p, c = self.shape.patch, self.shape.channels
        dt = self.log_sigma.dtype
        xf = x.to(dt) / 255 if x.dtype == torch.uint8 else x.to(dt)
        h = self.encoder(to_tubelets(xf, p))  # (B T G G, 2C)
        h = h.reshape(b, n // TUBELET, s // p, s // p, 2 * c)
        return h[..., :c], h[..., c:]

    def decode(self, z: Tensor) -> Tensor:
        """$\\hat y$ ``(B, 2T, 3, S, S)`` of the latents ``z`` ``(B, T, G, G,
        C)``."""
        b, t, g, _, c = z.shape
        y = self.decoder(z.reshape(-1, c))  # (B T G G, 6, p, p)
        return from_tubelets(y, b, t, g)


def _init(vae: TubeletVAE) -> None:
    """V16's start of $\\ell$: the encoder's last rows of $\\ln s^2$ and
    their bias 0 ($s = 1$)."""
    head = vae.encoder[-1]
    assert isinstance(head, nn.Linear)
    c = vae.shape.channels
    with torch.no_grad():
        head.weight[c:].zero_()
        head.bias[c:].zero_()


def build(shape: Shape, *, seed: int, device: str, width: int = WIDTH) -> TubeletVAE:
    """The VAE of ``shape`` drawn on the CPU from ``seed`` (PyTorch's
    initialization, the global RNG left as it was; ``_init``), on
    ``device``."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        vae = TubeletVAE(shape, width)
    _init(vae)
    return vae.to(device)


def neg_elbo(vae: TubeletVAE, x: Tensor, u: Tensor, eps: Tensor) -> dict[str, Tensor]:
    r"""The mean over the stacks ``x`` u8 ``(B, n, 3, S, S)`` of $-\log N(y;
    \hat y, \sigma^2 I)$ (``nll``), KL (``kl``), their sum (``loss``) and
    $\lVert y - \hat y \rVert^2$ (``sq``), with $y$ = ``dequantize(x, u)``
    and $z = \mu + e^{\ell/2} \odot$ ``eps`` ``(B, T, G, G, C)``; and
    detached each channel's KL summed over the batch's tokens
    ``kl_channels`` ``(C,)``."""
    mu, logvar = vae.posterior(x)
    z = mu + (0.5 * logvar).exp() * eps
    y_hat = vae.decode(z)
    y = dequantize(x, u)
    nll = gauss_nll(y, y_hat, vae.log_sigma).mean()
    kl_el = gauss_kl(mu, logvar)
    kl = kl_el.flatten(1).sum(1).mean()
    sq = (y - y_hat).square().flatten(1).sum(1).mean()
    return {"loss": nll + kl, "nll": nll, "kl": kl, "sq": sq,
            "kl_channels": kl_el.detach().flatten(0, -2).sum(0)}  # fmt: skip


# -- the validation video -------------------------------------------------------


def _val_stacks(conf: Any, root: Path, count: int) -> tuple[str, Tensor]:
    """The validation video's name and its ``count`` stacks u8 whose last
    frames are spread evenly over it."""
    t = conf.data.tours
    names = [v for v in videos(root) if v != t.held_out]
    video = split_videos(names, DynConf().split_seed)["val"][0]
    reader = U8Reader(root / video)
    span = (t.frames - 1) * t.stride
    back = torch.arange(t.frames - 1, -1, -1) * t.stride
    last = torch.linspace(span, len(reader) - 1, count).round().long()
    return video, torch.stack([reader[e - back] for e in last])


@torch.no_grad()
def val_rows(vae: TubeletVAE, stacks: Tensor) -> dict[str, Any]:
    """The numbers of the validation stacks ``stacks`` u8 (module docstring),
    the noise of ``VAL_SEED``, ``EVAL_BATCH`` stacks at a time."""
    dev = vae.log_sigma.device
    gen = torch.Generator().manual_seed(VAL_SEED)
    c = vae.shape.channels
    sums = torch.zeros(4, dtype=torch.float64)
    kl_c = torch.zeros(c, dtype=torch.float64)
    tokens = 0
    for chunk in stacks.split(EVAL_BATCH):
        x = chunk.to(dev)
        mu = vae.posterior(x)[0]
        u = torch.rand(x.shape, generator=gen).to(dev)
        eps = torch.randn(mu.shape, generator=gen).to(dev)
        terms = neg_elbo(vae, x, u, eps)
        mse = (vae.decode(mu) - (x.float() + 0.5) / 256).square().mean()
        n = len(x)
        row = [terms["loss"] * n, terms["nll"] * n, terms["kl"] * n, mse * n]
        sums += torch.stack([v.double().cpu() for v in row])
        kl_c += terms["kl_channels"].double().cpu()
        tokens += mu[..., 0].numel()
    means = (sums / len(stacks)).tolist()
    per = (kl_c / tokens).tolist()
    return {
        "val_loss": means[0],
        "val_nll": means[1],
        "val_kl": means[2],
        "val_mse": means[3],
        "kl_channels": per,
        "used": sum(v > USED_KL for v in per),
        "log_sigma": float(vae.log_sigma),
    }


@torch.no_grad()
def picture(vae: TubeletVAE, stacks: Tensor) -> Tensor:
    """The image ``(H, W, 3)`` u8 of the stacks ``stacks`` u8 ``(k, n, 3, S,
    S)``: each a row of its frames, then a row of their decoding from
    $\\mu$."""
    x = stacks.to(vae.log_sigma.device)
    y = vae.decode(vae.posterior(x)[0]).clamp(0, 1).cpu()
    rows = torch.stack([stacks.float() / 255, y], 1).flatten(0, 1)  # (2k, n, 3, S, S)
    return tile(rows)


# -- a run ----------------------------------------------------------------------


def train(
    conf: Any,
    out: Path,
    *,
    root: Path,
    shape: Shape,
    lr: float,
    steps: int,
    batch: int,
    warmup: int,
    val_every: int,
    log_every: int = 100,
    width: int = WIDTH,
    val_count: int = VAL_COUNT,
) -> None:
    """Learn the VAE of ``shape`` (module docstring) on the 128 px data at
    ``root`` of ``conf`` (``hi128.hires_conf``) into ``out``:
    ``config.yaml``, ``vae.json`` (these settings), ``train.jsonl`` (every
    ``log_every`` steps the means since the last row of ``loss``, ``nll``,
    ``kl``, ``sq`` and ``grad_norm``; ``log_sigma``, ``lr``, ``sec``),
    ``val.jsonl``, ``recon/<step>.png`` and ``ckpt/<t>.pt`` at step 0, every
    ``val_every`` steps and the last.

    Raises:
        FloatingPointError: A mean of ``train.jsonl`` is not finite.
    """
    dev = torch.device(conf.device)
    seed = conf.seed
    settings: dict[str, Any] = {
        "shape": asdict(shape),
        "width": width,
        "data_version": conf.data.tours.data_version,
        "size": conf.data.tours.size,
        "lr": lr,
        "steps": steps,
        "batch": batch,
        "warmup": warmup,
        "val_every": val_every,
        "optimizer": "adamw(betas=(0.9, 0.999), eps=1e-8, weight_decay=0)",
        "seeds": {
            "init": seed,
            "draw": seed + DRAW_SEED,
            "noise": seed + NOISE_SEED,
            "val": VAL_SEED,
        },  # fmt: skip
        "determinism": configure_determinism(conf.device),
    }
    prov = of_diagnosis({})
    settings["provenance"] = {k: v for k, v in prov.items() if k != "settings"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(to_dict(conf), sort_keys=False))
    vae = build(shape, seed=seed, device=conf.device, width=width)
    opt = torch.optim.AdamW(vae.parameters(), lr=lr, weight_decay=0.0)
    units = Units(conf, root, "all", seed=seed + DRAW_SEED)
    video, val = _val_stacks(conf, root, val_count)
    pics = val[torch.linspace(0, len(val) - 1, PICTURE_STACKS).round().long()]
    settings["val"] = {"video": video, "count": len(val)}
    (out / "vae.json").write_text(json.dumps(settings, indent=1))
    noise = torch.Generator(device=dev).manual_seed(seed + NOISE_SEED)
    start = time.monotonic()
    val_log = (out / "val.jsonl").open("w")
    (out / "recon").mkdir(exist_ok=True)

    def save(step: int) -> None:
        frame = step * batch
        ckpt.save_eval(out, program="tok_vae", group="iid",
                       t=round(frame * conf.time.frame, 6), frame=frame,
                       modules={"vae": vae})  # fmt: skip
        row = val_rows(vae, val)
        val_log.write(
            json.dumps({"step": step, **row, "sec": time.monotonic() - start}) + "\n"
        )
        val_log.flush()
        write_png(out / "recon" / f"{step:06d}.png", picture(vae, pics))

    keys = ("loss", "nll", "kl", "sq", "grad_norm")
    acc = torch.zeros(len(keys), dtype=torch.float64, device=dev)
    n = 0
    log = (out / "train.jsonl").open("w")
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(units.draw, batch)
        for step in range(steps):
            if step % val_every == 0:
                save(step)
            x = nxt.result().to(dev, non_blocking=True)
            nxt = pool.submit(units.draw, batch)
            g = x.shape[-1] // shape.patch
            u = torch.rand(x.shape, generator=noise, device=dev)
            eps = torch.randn(len(x), x.shape[1] // TUBELET, g, g, shape.channels,
                              generator=noise, device=dev)  # fmt: skip
            rate = lr_at(step, lr=lr, warmup=warmup, steps=steps)
            for group in opt.param_groups:
                group["lr"] = rate
            terms = neg_elbo(vae, x, u, eps)
            opt.zero_grad(set_to_none=True)
            terms["loss"].backward()
            norm = torch.nn.utils.clip_grad_norm_(vae.parameters(), math.inf)
            opt.step()
            row = [terms[k].detach() for k in keys[:-1]]
            acc += torch.stack([*row, norm.detach()]).double()
            n += 1
            if (step + 1) % log_every == 0 or step + 1 == steps:
                means = (acc / n).tolist()
                if not all(map(math.isfinite, means)):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                rec = {"step": step + 1, **dict(zip(keys, means, strict=True))}
                rec |= {"log_sigma": float(vae.log_sigma.detach()), "lr": rate,
                        "sec": time.monotonic() - start}  # fmt: skip
                if dev.type == "cuda":
                    rec["max_mem"] = torch.cuda.max_memory_allocated(dev) / 2**30
                log.write(json.dumps(rec) + "\n")
                log.flush()
                acc.zero_()
                n = 0
    save(steps)
    log.close()
    val_log.close()


def load(path: Path, device: str) -> tuple[TubeletVAE, dict[str, Any]]:
    """The VAE at the checkpoint ``path`` (``<run>/ckpt/<t>.pt``) on
    ``device`` and its run's ``vae.json``."""
    settings = json.loads((path.parent.parent / "vae.json").read_text())
    vae = TubeletVAE(Shape(**settings["shape"]), settings["width"])
    ckpt.load_eval(path, {"vae": vae})
    return vae.to(device).eval(), settings


# -- the cache ------------------------------------------------------------------


@torch.no_grad()
def cache_video(
    vae: TubeletVAE, frames: U8Reader | Tensor, batch: int = CACHE_BATCH
) -> Tensor:
    """$\\mu$ fp16 ``(F - 1, G, G, C)`` (on the CPU) of every pair of
    consecutive frames $(g, g + 1)$ of the video ``frames`` ``(F, 3, S,
    S)`` u8, ``batch`` pairs at a time."""
    dev = vae.log_sigma.device
    out = []
    for a in range(0, len(frames) - 1, batch):
        clip = frames[a : min(a + batch, len(frames) - 1) + 1].to(dev)
        pairs = torch.stack([clip[:-1], clip[1:]], 1)  # (m, 2, 3, S, S)
        out.append(vae.posterior(pairs)[0][:, 0].half().cpu())
    return torch.cat(out)


def stack_pairs(first: Tensor, frames: int) -> Tensor:
    """The pairs ``(B, frames / 2)`` of the stacks whose first frames are
    ``first`` ``(B,)``: $\\tau, \\tau + 2, \\dots$ (module docstring)."""
    return first[:, None] + TUBELET * torch.arange(frames // TUBELET)


def fit_stats(mus: Sequence[Tensor]) -> tuple[Tensor, Tensor]:
    """Each channel's mean and standard deviation (the population's) float64
    ``(C,)`` over every token of the cached $\\mu$ ``mus`` (each ``(..., C)``)."""
    c = mus[0].shape[-1]
    s1 = torch.zeros(c, dtype=torch.float64)
    s2 = torch.zeros(c, dtype=torch.float64)
    count = 0
    for m in mus:
        x = m.reshape(-1, c).double()
        s1 += x.sum(0)
        count += len(x)
    mean = s1 / count
    for m in mus:
        s2 += (m.reshape(-1, c).double() - mean).square().sum(0)
    return mean, (s2 / count).sqrt()


@dataclass(frozen=True)
class Standardizer:
    """$(\\mu - m_c) / s_c$ of each channel $c$ (``mean``, ``std`` ``(C,)``)
    of $\\mu$ ``(..., C)``, in float32."""

    mean: Tensor
    std: Tensor

    def __call__(self, mu: Tensor) -> Tensor:
        m, s = self.mean.to(mu.device), self.std.to(mu.device)
        return ((mu.double() - m) / s).float()


def write_cache(path: Path, root: Path, out: Path, device: str) -> Path:
    """The cache (module docstring) of the VAE at the checkpoint ``path`` on
    the data at ``root`` into ``out``; ``stats.pt`` written last. Returns
    ``out``."""
    vae, settings = load(path, device)
    d = yaml.safe_load((path.parent.parent / "config.yaml").read_text())
    held = d["data"]["tours"]["held_out"]
    names = [v for v in videos(root) if v != held]
    out.mkdir(parents=True, exist_ok=True)
    mus = []
    for v in names:
        mu = cache_video(vae, U8Reader(root / v))
        torch.save(mu, out / f"{v}.pt")
        mus.append(mu)
    mean, std = fit_stats(mus)
    stats = {
        "ckpt": str(path.resolve()),
        "shape": settings["shape"],
        "data_version": settings["data_version"],
        "size": settings["size"],
        "held_out": held,
        "videos": names,
        "pairs": {v: len(m) for v, m in zip(names, mus, strict=True)},
        "mean": mean,
        "std": std,
    }
    torch.save(stats, out / "stats.pt")
    return out


def load_cache(
    cache: Path, names: Sequence[str] | None = None
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """The cached $\\mu$ of the videos ``names`` (all if None) and the
    cache's ``stats.pt``."""
    stats = torch.load(cache / "stats.pt", weights_only=False)
    which: Sequence[str] = stats["videos"] if names is None else names
    return {v: torch.load(cache / f"{v}.pt") for v in which}, stats


# -- the code -------------------------------------------------------------------


@torch.no_grad()
def vae_tokens(vae: TubeletVAE, std: Standardizer, x: Tensor) -> Tensor:
    """PA's tokens ``(B, 256, 32)`` float32 of the stacks ``x`` u8 ``(B, 8,
    3, S, S)``: $\\mu$ rounded to fp16 (the cache's precision), standardized
    (``std``) and merged (``merge``); no gradient reaches the VAE."""
    mu = vae.posterior(x)[0].half()
    return merge(std(mu))


def _check_size(x: Tensor, size: int) -> None:
    if x.shape[-1] != size:
        raise ValueError(
            f"the VAE reads stacks of {size} px, not {x.shape[-1]}: "
            "fnd_dyn encode --hires-data <the 128 px data_version>"
        )


def load_code(cache: Path, device: str) -> tuple[TubeletVAE, Standardizer, int]:
    """The VAE, the ``Standardizer`` and the stacks' size of the cache
    ``cache`` (its ``stats.pt``)."""
    stats = torch.load(cache / "stats.pt", weights_only=False)
    vae, _ = load(Path(stats["ckpt"]), device)
    return vae, Standardizer(stats["mean"], stats["std"]), stats["size"]


def mu_fn(arg: str, device: str) -> Callable[[Tensor], Tensor]:
    """``fnd_dyn``'s factory of the code ``vae`` (module docstring): the
    map from the 128 px stacks u8 ``(B, 8, 3, S, S)`` to their tokens
    flattened ``(B, 8192)`` float32 of the cache ``arg`` (its VAE and
    statistics), ``EVAL_BATCH`` at a time.

    Raises:
        ValueError: (of a call) The stacks are not of the VAE's size.
    """
    vae, std, size = load_code(Path(arg), device)

    def fn(x: Tensor) -> Tensor:
        _check_size(x, size)
        return torch.cat([vae_tokens(vae, std, c.to(device)).flatten(1)
                          for c in x.split(EVAL_BATCH)])  # fmt: skip

    return fn


# -- the CLI --------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> Path:
    p = argparse.ArgumentParser(prog="python -m exp.vision.tok_vae")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--hires-data", required=True, help="the 128 px data_version")
    t.add_argument("--shape", choices=list(SHAPES), required=True)
    t.add_argument("--lr", type=float, required=True)
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--val-every", type=int, default=2000)
    t.add_argument("--val-count", type=int, default=VAL_COUNT)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--width", type=int, default=WIDTH)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda")
    t.add_argument("--root", type=Path, help="the data (default: tours_root)")
    t.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("cache")
    c.add_argument("--ckpt", type=Path, required=True)
    c.add_argument("--root", type=Path, help="the data (default: the run's)")
    c.add_argument("--device", default="cuda")
    c.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "train":
        d = v16_config()
        d["seed"] = a.seed
        conf = hires_conf(d, a.hires_data, a.device)
        root = a.root or tours_root(a.hires_data)
        train(conf, a.out, root=root, shape=SHAPES[a.shape], lr=a.lr, steps=a.steps,
              batch=a.batch, warmup=a.warmup, val_every=a.val_every,
              log_every=a.log_every, width=a.width, val_count=a.val_count)  # fmt: skip
        return a.out
    configure_determinism(a.device)
    settings = json.loads((a.ckpt.parent.parent / "vae.json").read_text())
    root = a.root or tours_root(settings["data_version"])
    return write_cache(a.ckpt, root, a.out, a.device)


if __name__ == "__main__":
    main()
