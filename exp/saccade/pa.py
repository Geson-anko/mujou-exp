r"""Stage 2 Predictive Architecture (PA): single-frame spatial masked prediction.

Receives detached Stage 1 VAE tokens ``y_t: (B, 64, 32)``, masks a contiguous
spatial rectangle covering 25-75% of the ``8 x 8`` grid, and trains a 6-block
``HybridNorm`` ViT encoder (with ``--enc-mask-token`` zeroing masked inputs
before projection) together with a lightweight 1-block Pre-LN predictor.

For Stage 3, ``encode_full`` produces full-visible detached features
``E_t: (B, 64, 384)`` with zero gradient flowing back from Stage 3.
"""

import math
from contextlib import nullcontext
from functools import lru_cache
from typing import override

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

__all__ = [
    "BASE_WIDTH",
    "EMBED_SEED",
    "ENC_BLOCKS",
    "ENC_HEADS",
    "ENC_WIDTH",
    "HEAD_DIM",
    "INIT_STD",
    "MLP_RATIO",
    "PA_GRID",
    "PRECISIONS",
    "PRED_BLOCKS",
    "PRED_HEADS",
    "PRED_WIDTH",
    "PREDICTOR_SEED",
    "RMS_EPS",
    "TOKEN_DIM",
    "HybridNormBlock",
    "MuEmbed",
    "PAEncoder",
    "PAPredictor",
    "PreLNBlock",
    "build_pa",
    "draw_spatial_rect_masks",
    "draw_spatial_rect_masks_gpu",
    "encode_full",
    "pa_terms",
    "sincos_1d",
    "sincos_2d",
]

PA_GRID = 8
TOKEN_DIM = 32
ENC_WIDTH = 384
ENC_HEADS = 6
ENC_BLOCKS = 6
PRED_WIDTH = 256
PRED_HEADS = 4
PRED_BLOCKS = 1
MLP_RATIO = 4
INIT_STD = 0.02
RMS_EPS = 1e-6
BASE_WIDTH = 256
HEAD_DIM = 64
EMBED_SEED = 71
PREDICTOR_SEED = 23
PRECISIONS = ("fp32", "tf32", "bf16")


def sincos_1d(x: Tensor, dim: int) -> Tensor:
    """Fixed 1-D sinusoidal encoding ``(..., dim)`` in float64."""
    if dim % 2 != 0:
        raise ValueError(f"dim must be even for sincos_1d, got {dim}")
    half = dim // 2
    omega = 1.0 / 10000 ** (
        torch.arange(half, dtype=torch.float64, device=x.device) / half
    )
    a = x.double()[..., None] * omega
    return torch.cat([a.sin(), a.cos()], dim=-1)


def sincos_2d(grid: tuple[int, int], dim: int) -> Tensor:
    """Fixed 2-D row-major sinusoidal encoding ``(gh * gw, dim)`` in float32."""
    if dim % 4 != 0:
        raise ValueError(f"dim must be divisible by 4 for sincos_2d, got {dim}")
    gh, gw = grid
    quarter = dim // 4
    omega = 1.0 / 10000 ** (torch.arange(quarter, dtype=torch.float64) / quarter)
    rows, cols = torch.meshgrid(
        torch.arange(gh, dtype=torch.float64),
        torch.arange(gw, dtype=torch.float64),
        indexing="ij",
    )

    def code(pos: Tensor) -> Tensor:
        a = pos.reshape(-1, 1) * omega
        return torch.cat([a.sin(), a.cos()], dim=1)

    return torch.cat([code(rows), code(cols)], dim=1).float()


def _uniform_int(high: Tensor, gen: torch.Generator | None) -> Tensor:
    u = torch.rand(high.shape, generator=gen, dtype=torch.float64)
    return (u * high).floor().long().clamp(max=high - 1)


def draw_spatial_rect_masks(
    b: int, grid: int = PA_GRID, gen: torch.Generator | None = None
) -> Tensor:
    """Draw ``b`` contiguous spatial rectangle masks ``(b, grid * grid)`` bool
    (``True`` = hidden) with area in ``[ceil(0.25 * grid^2), floor(0.75 * grid^2)]``.

    For ``grid = 8``, area is in ``[16, 48]`` (25-75% of the 64 tokens).
    """
    if b < 0 or grid < 2:
        raise ValueError(
            f"draw_spatial_rect_masks requires b >= 0 and grid >= 2, got b={b}, grid={grid}"
        )
    if b == 0:
        return torch.zeros(0, grid * grid, dtype=torch.bool)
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
    r0 = _uniform_int(grid - hs + 1, gen)
    c0 = _uniform_int(grid - ws + 1, gen)
    r_idx = torch.arange(grid)[None, :]
    in_r = (r_idx >= r0[:, None]) & (r_idx < (r0 + hs)[:, None])
    in_c = (r_idx >= c0[:, None]) & (r_idx < (c0 + ws)[:, None])
    return (in_r[:, :, None] & in_c[:, None, :]).reshape(b, grid * grid)


def _build_valid_hw(grid: int, dev: torch.device) -> Tensor:
    lo = max(1, math.ceil(0.25 * grid * grid))
    hi = min(grid * grid - 1, math.floor(0.75 * grid * grid))
    pairs = [
        (h, w)
        for h in range(1, grid + 1)
        for w in range(1, grid + 1)
        if lo <= h * w <= hi
    ]
    return torch.tensor(pairs, dtype=torch.long, device=dev)


@lru_cache(maxsize=64)
def _cached_valid_hw(grid: int, device_key: str) -> Tensor:
    return _build_valid_hw(grid, torch.device(device_key))


def draw_spatial_rect_masks_gpu(
    b: int,
    grid: int = PA_GRID,
    *,
    mode: str = "single",
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Draw ``b`` spatial masks ``(b, grid * grid)`` bool (``True`` = hidden)
    directly on ``device`` with zero host-device synchronization.

    Modes:
        - ``"single"``: one contiguous rectangle with area in
          ``[ceil(0.25 * grid^2), floor(0.75 * grid^2)]``.
        - ``"multi_block"``: union of 2-4 smaller rectangles with total masked
          token count clamped to ``[1, min(grid^2 - 1, floor(0.75 * grid^2))]``.
    """
    if b < 0 or grid < 2:
        raise ValueError(
            f"draw_spatial_rect_masks_gpu requires b >= 0 and grid >= 2, got b={b}, grid={grid}"
        )
    if mode not in ("single", "multi_block"):
        raise ValueError(f"mode must be 'single' or 'multi_block', got {mode!r}")
    dev = torch.device(device)
    if b == 0:
        return torch.zeros(0, grid * grid, dtype=torch.bool, device=dev)

    if mode == "single":
        if torch.compiler.is_compiling():
            valid_hw = _build_valid_hw(grid, dev)
        else:
            dev_key = (
                f"cuda:{torch.cuda.current_device()}"
                if dev.type == "cuda" and dev.index is None
                else str(dev)
            )
            valid_hw = _cached_valid_hw(grid, dev_key)
        idx = torch.randint(valid_hw.shape[0], (b,), generator=generator, device=dev)
        hw = valid_hw[idx]
        hs, ws = hw[:, 0], hw[:, 1]
        r0 = (
            (torch.rand((b,), generator=generator, device=dev) * (grid - hs + 1))
            .floor()
            .long()
            .clamp(max=grid - hs)
        )
        c0 = (
            (torch.rand((b,), generator=generator, device=dev) * (grid - ws + 1))
            .floor()
            .long()
            .clamp(max=grid - ws)
        )
        r_idx = torch.arange(grid, device=dev)[None, :]
        in_r = (r_idx >= r0[:, None]) & (r_idx < (r0 + hs)[:, None])
        in_c = (r_idx >= c0[:, None]) & (r_idx < (c0 + ws)[:, None])
        return (in_r[:, :, None] & in_c[:, None, :]).reshape(b, grid * grid)

    max_blocks = 4
    max_side = max(1, grid // 2)
    min_side = 1 if grid < 4 else 2
    max_masked = min(grid * grid - 1, max(1, math.floor(0.75 * grid * grid)))

    n_blocks = torch.randint(2, max_blocks + 1, (b, 1), generator=generator, device=dev)
    active = torch.arange(max_blocks, device=dev)[None, :] < n_blocks
    hs = torch.randint(
        min_side, max_side + 1, (b, max_blocks), generator=generator, device=dev
    )
    ws = torch.randint(
        min_side, max_side + 1, (b, max_blocks), generator=generator, device=dev
    )
    r0 = (
        (torch.rand((b, max_blocks), generator=generator, device=dev) * (grid - hs + 1))
        .floor()
        .long()
        .clamp(max=grid - hs)
    )
    c0 = (
        (torch.rand((b, max_blocks), generator=generator, device=dev) * (grid - ws + 1))
        .floor()
        .long()
        .clamp(max=grid - ws)
    )
    g_idx = torch.arange(grid, device=dev)[None, None, :]
    in_r = (g_idx >= r0[:, :, None]) & (g_idx < (r0 + hs)[:, :, None])
    in_c = (g_idx >= c0[:, :, None]) & (g_idx < (c0 + ws)[:, :, None])
    blocks = (in_r[:, :, :, None] & in_c[:, :, None, :]).reshape(
        b, max_blocks, grid * grid
    )
    blocks = blocks & active[:, :, None]
    cum_union = blocks.cumsum(dim=1) > 0
    within_cap = cum_union.sum(dim=-1) <= max_masked
    valid_prefix = within_cap.cumprod(dim=1).bool()
    return (blocks & valid_prefix[:, :, None]).any(dim=1)


def _apply_rms_norm(norm: nn.RMSNorm, x: Tensor) -> Tensor:
    if norm.weight is not None and x.dtype != norm.weight.dtype:
        return norm(x.to(norm.weight.dtype)).to(x.dtype)
    return norm(x)


class MuEmbed(nn.Module):
    """Patch token embedding with pre-projection masking and fixed 2-D sincos positions."""

    def __init__(
        self,
        dim_in: int = TOKEN_DIM,
        grid: int = PA_GRID,
        dim: int = ENC_WIDTH,
        mask_token: bool = True,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(dim_in, dim)
        self.register_buffer("pos", sincos_2d((grid, grid), dim), persistent=False)
        self.pos: Tensor
        self.mask_token: nn.Parameter | None = (
            nn.Parameter(torch.empty(dim)) if mask_token else None
        )
        self._init_weights(dim_in)

    def _init_weights(self, dim_in: int) -> None:
        std = 1.0 / math.sqrt(dim_in)
        nn.init.trunc_normal_(self.proj.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(self.proj.bias)
        if self.mask_token is not None:
            nn.init.trunc_normal_(
                self.mask_token, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD
            )

    @override
    def forward(self, x: Tensor, hidden: Tensor | None = None) -> Tensor:
        if self.mask_token is not None and hidden is not None:
            # Zero masked input tokens BEFORE proj so NaNs/values in hidden rows never leak.
            x_vis = torch.where(hidden[..., None], 0.0, x)
            proj_vis = self.proj(x_vis)
            tok = torch.where(
                hidden[..., None], self.mask_token.to(proj_vis.dtype), proj_vis
            )
        else:
            tok = self.proj(x)
        return tok + self.pos.to(tok.dtype)


class HybridNormBlock(nn.Module):
    """HybridNorm transformer block: QKV-RMSNorm in attention, no pre-norm,
    and Post-RMSNorm after FFN.
    """

    def __init__(self, dim: int = ENC_WIDTH, heads: int = ENC_HEADS) -> None:
        super().__init__()
        if dim < 1 or heads < 1 or dim % heads != 0:
            raise ValueError(f"dim {dim} must be a positive multiple of heads {heads}")
        head_dim = dim // heads
        self._heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.fc1 = nn.Linear(dim, MLP_RATIO * dim)
        self.fc2 = nn.Linear(MLP_RATIO * dim, dim)
        self.q_norm = nn.RMSNorm(head_dim, eps=RMS_EPS)
        self.k_norm = nn.RMSNorm(head_dim, eps=RMS_EPS)
        self.v_norm = nn.RMSNorm(head_dim, eps=RMS_EPS)
        self.ffn_norm = nn.RMSNorm(dim, eps=RMS_EPS)

    @override
    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        n, length, d = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(n, length, 3, self._heads, d // self._heads)
            .permute(2, 0, 3, 1, 4)
        )
        q = _apply_rms_norm(self.q_norm, q)
        k = _apply_rms_norm(self.k_norm, k)
        v = _apply_rms_norm(self.v_norm, v)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(a.transpose(1, 2).reshape(n, length, d))
        x = x + self.fc2(F.gelu(self.fc1(x)))
        return _apply_rms_norm(self.ffn_norm, x)


class PreLNBlock(nn.Module):
    """Standard Pre-LN transformer block."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim < 1 or heads < 1 or dim % heads != 0:
            raise ValueError(f"dim {dim} must be a positive multiple of heads {heads}")
        self._heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, MLP_RATIO * dim)
        self.fc2 = nn.Linear(MLP_RATIO * dim, dim)

    @override
    def forward(self, x: Tensor) -> Tensor:
        n, length, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(n, length, 3, self._heads, d // self._heads)
            .permute(2, 0, 3, 1, 4)
        )
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(n, length, d))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class PAEncoder(nn.Module):
    """Stage 2 PA encoder: ``MuEmbed`` + 6 ``HybridNormBlock``s + ``Identity``."""

    def __init__(
        self,
        *,
        dim_in: int = TOKEN_DIM,
        grid: int = PA_GRID,
        width: int = ENC_WIDTH,
        heads: int = ENC_HEADS,
        depth: int = ENC_BLOCKS,
        mask_token: bool = True,
        checkpoint_blocks: bool = False,
    ) -> None:
        super().__init__()
        self.width = width
        self.heads = heads
        self.depth = depth
        self.embed = MuEmbed(dim_in=dim_in, grid=grid, dim=width, mask_token=mask_token)
        self.blocks = nn.ModuleList(
            [HybridNormBlock(width, heads) for _ in range(depth)]
        )
        self.norm = nn.Identity()
        self._checkpoint = checkpoint_blocks

    @override
    def forward(self, tokens: Tensor, hidden: Tensor | None = None) -> Tensor:
        x = self.embed(tokens, hidden)
        again = self._checkpoint and torch.is_grad_enabled()
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False) if again else block(x)
        return self.norm(x)


class PAPredictor(nn.Module):
    """Lightweight 1-block Pre-LN predictor completing masked PA tokens."""

    def __init__(
        self,
        *,
        width_in: int = ENC_WIDTH,
        grid: int = PA_GRID,
        dim: int = PRED_WIDTH,
        heads: int = PRED_HEADS,
        depth: int = PRED_BLOCKS,
        out_dim: int = TOKEN_DIM,
    ) -> None:
        super().__init__()
        self.embed = nn.Linear(width_in, dim)
        self.mask_token = nn.Parameter(torch.empty(dim))
        self.register_buffer("pos", sincos_2d((grid, grid), dim), persistent=False)
        self.pos: Tensor
        self.blocks = nn.ModuleList([PreLNBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, out_dim)

    @override
    def forward(self, context: Tensor, hidden: Tensor) -> Tensor:
        # Zero masked context rows before embed to ensure zero leakage from masked tokens.
        c = self.embed(torch.where(hidden[..., None], 0.0, context))
        x = torch.where(hidden[..., None], self.mask_token.to(c.dtype), c)
        x = x + self.pos.to(c.dtype)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))


def _init_pa_encoder(encoder: PAEncoder, *, param: str = "mup") -> None:
    k = encoder.width / BASE_WIDTH
    mup_scale = k**-0.5 if param == "mup" and k != 1.0 else 1.0
    with torch.no_grad():
        for block in encoder.blocks:
            for mod in block.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.trunc_normal_(
                        mod.weight, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD
                    )
                    nn.init.zeros_(mod.bias)
                    if mup_scale != 1.0:
                        mod.weight.mul_(mup_scale)
                elif isinstance(mod, nn.RMSNorm):
                    nn.init.ones_(mod.weight)


def _init_pa_predictor(
    predictor: PAPredictor, *, width_in: int, param: str = "mup"
) -> None:
    lecun = {id(predictor.embed), id(predictor.out)}
    with torch.no_grad():
        for mod in predictor.modules():
            if isinstance(mod, nn.Linear):
                std = 1.0 / math.sqrt(mod.in_features) if id(mod) in lecun else INIT_STD
                nn.init.trunc_normal_(mod.weight, std=std, a=-2 * std, b=2 * std)
                nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.trunc_normal_(
            predictor.mask_token, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD
        )
        if param == "mup":
            k = width_in / BASE_WIDTH
            if k != 1.0:
                predictor.embed.weight.mul_(k**-0.5)


def build_pa(
    *,
    seed: int = 0,
    device: str = "cpu",
    dim_in: int = TOKEN_DIM,
    grid: int = PA_GRID,
    width: int = ENC_WIDTH,
    heads: int = ENC_HEADS,
    depth: int = ENC_BLOCKS,
    pred_width: int = PRED_WIDTH,
    pred_heads: int = PRED_HEADS,
    pred_depth: int = PRED_BLOCKS,
    mask_token: bool = True,
    checkpoint_blocks: bool = False,
    param: str = "mup",
) -> tuple[PAEncoder, PAPredictor]:
    """Build ``(PAEncoder, PAPredictor)`` deterministically on CPU and move to ``device``."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + EMBED_SEED)
        encoder = PAEncoder(
            dim_in=dim_in,
            grid=grid,
            width=width,
            heads=heads,
            depth=depth,
            mask_token=mask_token,
            checkpoint_blocks=checkpoint_blocks,
        )
        torch.manual_seed(seed)
        _init_pa_encoder(encoder, param=param)
        torch.manual_seed(seed + PREDICTOR_SEED)
        predictor = PAPredictor(
            width_in=width,
            grid=grid,
            dim=pred_width,
            heads=pred_heads,
            depth=pred_depth,
            out_dim=dim_in,
        )
        _init_pa_predictor(predictor, width_in=width, param=param)
    return encoder.to(device), predictor.to(device)


def _autocast(device: torch.device, precision: str):
    return (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if precision == "bf16"
        else nullcontext()
    )


def pa_terms(
    encoder: PAEncoder,
    predictor: PAPredictor,
    y: Tensor,
    hidden: Tensor,
    *,
    precision: str = "fp32",
) -> dict[str, Tensor]:
    """Compute Stage 2 PA masked prediction loss and diagnostics.

    Args:
        encoder: ``PAEncoder`` instance.
        predictor: ``PAPredictor`` instance.
        y: Detached Stage 1 tokens ``(B, 64, 32)``.
        hidden: Boolean mask ``(B, 64)`` (``True`` = hidden).
        precision: One of ``("fp32", "tf32", "bf16")``.

    Returns:
        Dict with ``loss`` (scalar), ``per`` ``(B,)`` detached,
        ``predictions`` ``(B, 64, 32)`` detached, and ``h_ctx`` ``(B, 64, 384)``.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, not {precision!r}")
    out_dtype = y.dtype
    with _autocast(y.device, precision):
        h = encoder(y, hidden)
        h_ctx = torch.where(hidden[..., None], 0.0, h)
        y_hat = predictor(h_ctx, hidden).to(out_dtype)
    # Compute masked L2 error on hidden positions only (visible targets take no part).
    err = (y_hat - y).square().mean(-1)  # (B, 64)
    per = (err * hidden).sum(1) / hidden.sum(1).clamp(min=1)
    loss = per.mean()
    return {
        "loss": loss,
        "per": per.detach(),
        "predictions": y_hat.detach(),
        "h_ctx": h_ctx,
    }


@torch.no_grad()
def encode_full(
    encoder: PAEncoder,
    y: Tensor,
    *,
    precision: str = "fp32",
) -> Tensor:
    """Encode all 64 visible tokens for Stage 3 with zero downstream credit.

    Returns:
        Detached ``E_t`` of shape ``(B, 64, width)`` in ``y.dtype``.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, not {precision!r}")
    with _autocast(y.device, precision):
        out = encoder(y, hidden=None)
    return out.to(y.dtype).detach()
