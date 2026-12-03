r"""The first level of the VAE -> PA stage (``plans/vae-pa.md`` 2.2, 8,
9.3): a VAE of tubelets that compresses space only, each token a function of
its own tubelet's pixels. It learns together with PA (``pa``), by its own
ELBO alone.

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
stack's values and latents, the mean over the stacks.

**The tokens** (``merge``, ``tokens``): $\mu$ as it is (no standardization,
2.2), of ``t8c8`` each 2 x 2 of the 16 x 16 grid merged into one token of 32
(channel $(2 a + b) C + c$ of the square's row $a$, column $b$): 256 tokens
x 32 of both shapes, PA's input and target, and the code ``vae``
(``pa.vae_fn``).
"""

import math
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from exp.lib.elbo import dequantize, gauss_kl, gauss_nll
from exp.lib.png import tile

__all__ = [
    "PA_GRID",
    "SHAPES",
    "SIGMA0_SQ",
    "TUBELET",
    "Shape",
    "WIDTH",
    "TubeletVAE",
    "build",
    "from_tubelets",
    "merge",
    "neg_elbo",
    "picture",
    "to_tubelets",
    "tokens",
    "unmerge",
]

TUBELET = 2  # frames of a tubelet
PA_GRID = 8  # PA's grid of positions (8 x 8 a time)
WIDTH = 64  # the convs' channels at the tubelet's size (twice that below it)
SIGMA0_SQ = 0.0743  # V16's sigma^2 at the start (ModelConf.sigma0_sq)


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


def unmerge(merged: Tensor, grid: int) -> Tensor:
    """The inverse of ``merge``: PA's ``(B, T 8 8, f^2 C)`` back to ``(B, T,
    G, G, C)`` for $G =$ ``grid`` and $f = G / 8$."""
    if grid <= 0 or grid % PA_GRID != 0:
        raise ValueError(f"grid must be a positive multiple of {PA_GRID}, got {grid}")
    b, n, d = merged.shape
    per_t = PA_GRID * PA_GRID
    f = grid // PA_GRID
    if n % per_t != 0:
        raise ValueError(f"token count {n} must be a multiple of {per_t}")
    if d % (f * f) != 0:
        raise ValueError(f"token dim {d} must be a multiple of {f * f}")
    t, c = n // per_t, d // (f * f)
    x = merged.reshape(b, t, PA_GRID, PA_GRID, f, f, c).permute(0, 1, 2, 4, 3, 5, 6)
    return x.reshape(b, t, grid, grid, c)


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


def neg_elbo(
    vae: TubeletVAE,
    x: Tensor,
    u: Tensor,
    eps: Tensor,
    *,
    beta: float = 1.0,
    amp_bf16: bool = False,
) -> dict[str, Tensor]:
    r"""The mean over the stacks ``x`` u8 ``(B, n, 3, S, S)`` of $-\log N(y;
    \hat y, \sigma^2 I)$ (``nll``), KL (``kl``), their $\beta$-weighted sum
    $-\log N + \beta\,\mathrm{KL}$ (``loss``) and $\lVert y - \hat y \rVert^2$
    (``sq``), with $y$ = ``dequantize(x, u)`` and $z = \mu + e^{\ell/2} \odot$
    ``eps`` ``(B, T, G, G, C)``; $\mu$ ``mu`` ``(B, T, G, G, C)`` (attached:
    the caller detaches it); and detached each channel's raw (unweighted) KL
    summed over the batch's tokens ``kl_channels`` ``(C,)``. With
    ``amp_bf16=True``, ``vae.posterior`` and ``vae.decode`` run in bfloat16
    autocast while ``mu``, ``logvar``, ``y_hat``, and the ELBO scalars remain in
    ``vae.log_sigma.dtype`` (fp32).

    Raises:
        ValueError: ``beta`` is negative or not finite.
    """
    if not (0.0 <= beta < math.inf):
        raise ValueError(f"beta must be finite and >= 0, got {beta!r}")
    dt = vae.log_sigma.dtype
    dev_type = vae.log_sigma.device.type
    ctx = (
        torch.autocast(device_type=dev_type, dtype=torch.bfloat16)
        if amp_bf16
        else nullcontext()
    )
    with ctx:
        mu_raw, logvar_raw = vae.posterior(x)
    mu, logvar = mu_raw.to(dt), logvar_raw.to(dt)
    z = mu + (0.5 * logvar).exp() * eps
    with ctx:
        y_hat = vae.decode(z).to(dt)
    y = dequantize(x, u)
    nll = gauss_nll(y, y_hat, vae.log_sigma).mean()
    kl_el = gauss_kl(mu, logvar)
    kl = kl_el.flatten(1).sum(1).mean()
    sq = (y - y_hat).square().flatten(1).sum(1).mean()
    loss = nll if beta == 0.0 else (nll + kl if beta == 1.0 else nll + beta * kl)
    return {"loss": loss, "nll": nll, "kl": kl, "sq": sq, "mu": mu,
            "kl_channels": kl_el.detach().flatten(0, -2).sum(0)}  # fmt: skip


@torch.no_grad()
def tokens(vae: TubeletVAE, x: Tensor) -> Tensor:
    r"""PA's tokens ``(B, 256, 32)`` of the stacks ``x`` u8 ``(B, 8, 3, S,
    S)``: $\mu$ merged (``merge``), no gradient."""
    return merge(vae.posterior(x)[0])


@torch.no_grad()
def picture(vae: TubeletVAE, stacks: Tensor) -> Tensor:
    """The image ``(H, W, 3)`` u8 of the stacks ``stacks`` u8 ``(k, n, 3, S,
    S)``: each a row of its frames, then a row of their decoding from
    $\\mu$."""
    x = stacks.to(vae.log_sigma.device)
    y = vae.decode(vae.posterior(x)[0]).clamp(0, 1).cpu()
    rows = torch.stack([stacks.float() / 255, y], 1).flatten(0, 1)  # (2k, n, 3, S, S)
    return tile(rows)
