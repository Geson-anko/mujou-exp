r"""Stage 1 spatial PatchVAE (``p8c8``) for single-frame foveated glimpses.

Each ``8 x 8`` pixel patch of a ``128 x 128`` RGB frame is encoded and decoded
independently (zero cross-patch leakage, no cross-sample normalization),
yielding ``16 x 16 x 8`` latents merged ``2 x 2`` into ``64 x 32`` tokens for
Stage 2 PA. Trained strictly by its local $\beta$-ELBO with zero downstream
credit from Stage 2 or Stage 3.
"""

import math
from contextlib import nullcontext
from typing import override

import torch
from torch import Tensor, nn

from exp.lib.elbo import LEVELS, gauss_kl, gauss_nll
from exp.lib.png import tile

__all__ = [
    "CHANNELS",
    "PA_GRID",
    "PATCH",
    "SIGMA0_SQ",
    "SIZE",
    "TOKEN_DIM",
    "WIDTH",
    "PatchVAE",
    "build_vae",
    "from_patches",
    "merge",
    "neg_elbo",
    "picture",
    "to_patches",
    "tokens",
    "unmerge",
]

PATCH = 8
CHANNELS = 8
WIDTH = 64
PA_GRID = 8
SIZE = 128
TOKEN_DIM = 4 * CHANNELS  # 2x2 merge of 8 channels -> 32
SIGMA0_SQ = 0.0743  # initial decoder pixel variance sigma^2


def to_patches(x: Tensor, patch: int = PATCH) -> Tensor:
    """Split images ``(B, C, H, W)`` into row-major patches ``(B * G_h * G_w, C, patch, patch)``."""
    b, c, h, w = x.shape
    if h % patch != 0 or w % patch != 0:
        raise ValueError(f"image size {(h, w)} must be divisible by patch {patch}")
    gh, gw = h // patch, w // patch
    patches = x.reshape(b, c, gh, patch, gw, patch).permute(0, 2, 4, 1, 3, 5)
    return patches.reshape(b * gh * gw, c, patch, patch)


def from_patches(patches: Tensor, b: int, grid: int = 16) -> Tensor:
    """Invert ``to_patches``: ``(B * grid * grid, C, p, p)`` -> ``(B, C, grid * p, grid * p)``."""
    c, p, _ = patches.shape[1:]
    x = patches.reshape(b, grid, grid, c, p, p).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, c, grid * p, grid * p)


def merge(latents: Tensor) -> Tensor:
    """Merge ``(B, G, G, C)`` latents ``f x f`` (``f = G // PA_GRID``) into ``(B, 64, f^2 * C)``."""
    b, g, gw, c = latents.shape
    if g != gw or g <= 0 or g % PA_GRID != 0:
        raise ValueError(
            f"latent grid must be square and divisible by {PA_GRID}, got {(g, gw)}"
        )
    f = g // PA_GRID
    x = latents.reshape(b, PA_GRID, f, PA_GRID, f, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, PA_GRID * PA_GRID, f * f * c)


def unmerge(merged: Tensor, grid: int = 16) -> Tensor:
    """Invert ``merge``: ``(B, 64, f^2 * C)`` -> ``(B, grid, grid, C)``."""
    if grid <= 0 or grid % PA_GRID != 0:
        raise ValueError(f"grid must be a positive multiple of {PA_GRID}, got {grid}")
    b, n, d = merged.shape
    per_frame = PA_GRID * PA_GRID
    if n != per_frame:
        raise ValueError(f"token count must be {per_frame}, got {n}")
    f = grid // PA_GRID
    if d % (f * f) != 0:
        raise ValueError(f"token dim {d} must be divisible by {f * f}")
    c = d // (f * f)
    x = merged.reshape(b, PA_GRID, PA_GRID, f, f, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, grid, grid, c)


class PatchVAE(nn.Module):
    """Single-frame patch-local convolutional VAE (``p8c8`` by default).

    Args:
        patch: Square patch size (must be ``4 * 2**k`` for integer ``k >= 0``).
        channels: Latent channels per patch.
        width: Base convolution channels at patch resolution.
        in_channels: Input image channels (3 for RGB).
    """

    def __init__(
        self,
        patch: int = PATCH,
        channels: int = CHANNELS,
        width: int = WIDTH,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        downs = int(math.log2(patch // 4))
        if patch < 4 or 4 * (2**downs) != patch:
            raise ValueError(f"patch {patch} must be 4 * 2**k")
        self.patch = patch
        self.channels = channels
        self.width = width
        self.in_channels = in_channels

        enc: list[nn.Module] = [nn.Conv2d(in_channels, width, 3, 1, 1), nn.GELU()]
        chans = width
        for _ in range(downs):
            enc += [nn.Conv2d(chans, 2 * chans, 4, 2, 1), nn.GELU()]
            chans *= 2
        enc += [nn.Flatten(), nn.Linear(chans * 16, 2 * channels)]
        self.encoder = nn.Sequential(*enc)

        dec: list[nn.Module] = [
            nn.Linear(channels, chans * 16),
            nn.Unflatten(1, (chans, 4, 4)),
        ]
        for i in range(downs):
            nxt = width if i == downs - 1 else chans // 2
            dec += [nn.GELU(), nn.ConvTranspose2d(chans, nxt, 4, 2, 1)]
            chans = nxt
        dec += [nn.GELU(), nn.Conv2d(chans, in_channels, 3, 1, 1)]
        self.decoder = nn.Sequential(*dec)
        self.log_sigma = nn.Parameter(torch.tensor(0.5 * math.log(SIGMA0_SQ)))
        self._init_logvar()

    def _init_logvar(self) -> None:
        """Zero-initialize ``logvar`` rows in ``encoder[-1]`` so ``s = 1`` at init."""
        head = self.encoder[-1]
        assert isinstance(head, nn.Linear)
        c = self.channels
        with torch.no_grad():
            head.weight[c:].zero_()
            head.bias[c:].zero_()

    def posterior(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Compute ``(mu, logvar)`` each ``(B, G, G, channels)`` for ``x`` ``(B, 3, H, W)``."""
        b, _, h, w = x.shape
        p, c = self.patch, self.channels
        if h != w or h % p != 0:
            raise ValueError(f"expected square images divisible by {p}, got {(h, w)}")
        dt = self.log_sigma.dtype
        xf = x.to(dt) / 255.0 if x.dtype == torch.uint8 else x.to(dt)
        grid = h // p
        out = self.encoder(to_patches(xf, p)).reshape(b, grid, grid, 2 * c)
        return out[..., :c], out[..., c:]

    def decode(self, z: Tensor) -> Tensor:
        """Decode latents ``z`` ``(B, G, G, channels)`` to ``(B, in_channels, H, W)``."""
        b, grid, gw, c = z.shape
        if grid != gw:
            raise ValueError(f"expected square latent grid, got {(grid, gw)}")
        y = self.decoder(z.reshape(-1, c))
        return from_patches(y, b, grid)

    @override
    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self.posterior(x)


def build_vae(
    *,
    seed: int = 0,
    device: str = "cpu",
    patch: int = PATCH,
    channels: int = CHANNELS,
    width: int = WIDTH,
) -> PatchVAE:
    """Build ``PatchVAE`` deterministically on CPU from ``seed`` and move to ``device``."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        vae = PatchVAE(patch=patch, channels=channels, width=width)
    return vae.to(device)


def neg_elbo(
    vae: PatchVAE,
    x: Tensor,
    u: Tensor,
    eps: Tensor,
    *,
    beta: float = 1.0,
    amp_bf16: bool = False,
) -> dict[str, Tensor]:
    r"""Local per-dimension negative $\beta$-ELBO for ``PatchVAE``.

    Computes dequantized targets $y = (x + u) / 256$ in ``vae.log_sigma.dtype``
    (preserving float64 precision in oracle tests) and scales ``loss`` by
    $1 / D$ where $D = 3 \cdot H \cdot W$ (49,152 for ``128 x 128`` RGB).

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
    z = mu + (0.5 * logvar).exp() * eps.to(dt)
    with ctx:
        y_hat = vae.decode(z).to(dt)
    y = (x.to(dt) + u.to(dt)) / LEVELS
    nll = gauss_nll(y, y_hat, vae.log_sigma).mean()
    kl_el = gauss_kl(mu, logvar)
    kl = kl_el.flatten(1).sum(1).mean()
    sq = (y - y_hat).square().flatten(1).sum(1).mean()
    raw_elbo = nll if beta == 0.0 else (nll + kl if beta == 1.0 else nll + beta * kl)
    d_vals = x[0].numel()
    loss = raw_elbo / d_vals
    return {
        "loss": loss,
        "nll": nll,
        "kl": kl,
        "sq": sq,
        "mu": mu,
        "logvar": logvar,
        "y_hat": y_hat,
        "kl_channels": kl_el.detach().flatten(0, -2).sum(0),
    }


@torch.no_grad()
def tokens(vae: PatchVAE, x: Tensor) -> Tensor:
    """Return detached Stage 2 tokens ``(B, 64, 32)`` from ``PatchVAE``."""
    return merge(vae.posterior(x)[0]).detach()


@torch.no_grad()
def picture(vae: PatchVAE, images: Tensor) -> Tensor:
    """Render side-by-side input/reconstruction grid ``(H_img, W_img, 3)`` uint8."""
    x = images.to(vae.log_sigma.device)
    y_hat = vae.decode(vae.posterior(x)[0]).clamp(0.0, 1.0).cpu()
    inp = images.float().cpu() / 255.0 if images.dtype == torch.uint8 else images.cpu()
    rows = torch.stack([inp, y_hat], dim=0)  # (2, B, 3, H, W)
    return tile(rows)
