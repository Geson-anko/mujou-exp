"""Exponential-decay foveated resize in pure PyTorch.

Ports the mathematical specification of ``focus-resize`` so the sensor can be
modified freely inside ``mujou-exp`` and executed as a differentiable, batched
GPU warp via ``torch.nn.functional.grid_sample``.

Radial resolution profile (source distance ``d`` to output radius ``rho``):

    d(rho)/dd = 1                       for d <= r
              = exp(-beta * (d - r))    for r < d <= R
              = 0                       for d > R

Forward map ``G(d)`` and closed-form inverse ``f(rho)``:

    G(d)   = r + (1 - exp(-beta * (d - r))) / beta   (d > r)
    f(rho) = r - ln(1 - beta * (rho - r)) / beta     (rho > r)
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

__all__ = [
    "ExponentialFoveation",
    "action_to_focus",
    "build_sampling_grid",
    "focus_resize",
    "focus_resize_multi",
]

_SOLVE_ITERATIONS = 100
_KEPT_TOLERANCE = 1e-6
_CENTER_GUARD = 1e-12
_LOG_ARG_MIN = 1e-12


def _solve_decay_rate(
    retention_radius: float,
    cutoff_radius: float,
    target_out_radius: float,
) -> float:
    """Solve beta > 0 such that G(cutoff_radius) == target_out_radius."""
    span = cutoff_radius - retention_radius
    target = target_out_radius - retention_radius
    if not (
        math.isfinite(retention_radius)
        and math.isfinite(cutoff_radius)
        and math.isfinite(target_out_radius)
        and retention_radius >= 0.0
        and 0.0 < target < span
    ):
        raise ValueError(
            "0 <= retention_radius < target_out_radius < cutoff_radius required: "
            f"r={retention_radius}, target={target_out_radius}, R={cutoff_radius}"
        )

    def phi(beta: float) -> float:
        return -math.expm1(-beta * span) / beta

    low = 1e-8
    high = 1.0
    while phi(high) > target:
        high *= 2.0
    for _ in range(_SOLVE_ITERATIONS):
        mid = 0.5 * (low + high)
        if phi(mid) > target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


@dataclass(frozen=True)
class ExponentialFoveation:
    """Pure 1-D radial foveation profile with exponential peripheral decay."""

    retention_radius: float
    cutoff_radius: float
    decay_rate: float

    @classmethod
    def filling(
        cls,
        retention_radius: float,
        cutoff_radius: float,
        out_half_diagonal: float,
    ) -> ExponentialFoveation:
        """Filling mode: auto-solve ``decay_rate`` so ``cutoff_radius`` maps to
        ``out_half_diagonal`` with no black border inside the output frame.
        """
        beta = _solve_decay_rate(retention_radius, cutoff_radius, out_half_diagonal)
        return cls(
            retention_radius=float(retention_radius),
            cutoff_radius=float(cutoff_radius),
            decay_rate=beta,
        )

    @classmethod
    def spotlight(
        cls,
        retention_radius: float,
        cutoff_radius: float,
        decay_rate: float,
    ) -> ExponentialFoveation:
        """Spotlight mode: explicit ``decay_rate`` with cutoff rejection beyond ``R``."""
        if not (
            math.isfinite(retention_radius)
            and math.isfinite(cutoff_radius)
            and math.isfinite(decay_rate)
            and retention_radius >= 0.0
            and retention_radius < cutoff_radius
            and decay_rate > 0.0
        ):
            raise ValueError(
                "spotlight requires 0 <= retention_radius < cutoff_radius and "
                f"decay_rate > 0: r={retention_radius}, R={cutoff_radius}, "
                f"beta={decay_rate}"
            )
        return cls(
            retention_radius=float(retention_radius),
            cutoff_radius=float(cutoff_radius),
            decay_rate=float(decay_rate),
        )

    def to_source_distance(self, out_radius: Tensor) -> Tensor:
        """Inverse map ``f(rho) -> d`` preserving input shape ``(...)``."""
        r = self.retention_radius
        beta = self.decay_rate
        inner = (1.0 - beta * (out_radius - r)).clamp_min(_LOG_ARG_MIN)
        outer = r - torch.log(inner) / beta
        return torch.where(out_radius <= r, out_radius, outer)

    def to_out_radius(self, source_distance: Tensor) -> Tensor:
        """Forward map ``G(d) -> rho`` preserving input shape ``(...)``."""
        r = self.retention_radius
        beta = self.decay_rate
        outer = r - torch.expm1(-beta * (source_distance - r)) / beta
        return torch.where(source_distance <= r, source_distance, outer)

    def local_resolution(self, source_distance: Tensor) -> Tensor:
        """Analytical local resolution ``d(rho)/dd`` preserving shape ``(...)``."""
        r = self.retention_radius
        beta = self.decay_rate
        decay = torch.exp(-beta * (source_distance - r).clamp_min(0.0))
        res = torch.where(source_distance <= r, torch.ones_like(source_distance), decay)
        return torch.where(
            source_distance <= self.cutoff_radius + _KEPT_TOLERANCE,
            res,
            torch.zeros_like(source_distance),
        )


def action_to_focus(action: Tensor, src_size: tuple[int, int]) -> Tensor:
    """Map normalized action ``(..., 2)`` in ``[-1, 1]^2`` to source pixel
    coordinates ``(x, y)`` in ``[0, W - 1] x [0, H - 1]``.

    Args:
        action: ``(..., 2)`` normalized ``(x, y)`` coordinates.
        src_size: ``(width, height)`` of the source frame.
    """
    width, height = src_size
    if width < 2 or height < 2:
        raise ValueError(f"src_size must be at least (2, 2), got {src_size}")
    scale = torch.tensor(
        [(width - 1) * 0.5, (height - 1) * 0.5],
        dtype=action.dtype,
        device=action.device,
    )
    return (action + 1.0) * scale


def _resolve_foveation(
    retention_radius: float,
    cutoff_radius: float,
    out_size: tuple[int, int],
    decay_rate: float | None,
) -> ExponentialFoveation:
    """Construct filling or spotlight foveation profile after validating out_size."""
    out_w, out_h = out_size
    if out_w < 2 or out_h < 2:
        raise ValueError(f"out_size must be at least (2, 2), got {out_size}")
    out_half_diag = math.hypot((out_w - 1) * 0.5, (out_h - 1) * 0.5)
    if decay_rate is None:
        return ExponentialFoveation.filling(
            retention_radius, cutoff_radius, out_half_diag
        )
    return ExponentialFoveation.spotlight(retention_radius, cutoff_radius, decay_rate)


def _radial_offsets(
    foveation: ExponentialFoveation,
    out_size: tuple[int, int],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build single-glimpse radial pixel offsets ``(dx, dy, kept)`` of shape ``(out_h, out_w)``."""
    out_w, out_h = out_size
    if out_w < 2 or out_h < 2:
        raise ValueError(f"out_size must be at least (2, 2), got {out_size}")

    center_x = (out_w - 1) * 0.5
    center_y = (out_h - 1) * 0.5

    cols = torch.arange(out_w, dtype=dtype, device=device) - center_x
    rows = torch.arange(out_h, dtype=dtype, device=device) - center_y
    offset_y, offset_x = torch.meshgrid(rows, cols, indexing="ij")  # (out_h, out_w)

    out_radius = torch.hypot(offset_x, offset_y)
    source_distance = foveation.to_source_distance(out_radius)
    safe_radius = out_radius.clamp_min(_CENTER_GUARD)
    radial_scale = torch.where(
        out_radius > _CENTER_GUARD,
        source_distance / safe_radius,
        torch.zeros_like(out_radius),
    )

    dx = offset_x * radial_scale
    dy = offset_y * radial_scale
    kept = source_distance <= foveation.cutoff_radius + _KEPT_TOLERANCE
    return dx, dy, kept


def build_sampling_grid(
    focus: Tensor,
    foveation: ExponentialFoveation,
    out_size: tuple[int, int],
) -> tuple[Tensor, Tensor, Tensor]:
    """Build inverse-mapping pixel coordinates for batched focus points.

    Args:
        focus: ``(B, 2)`` source pixel coordinates ``(focus_x, focus_y)``.
        foveation: Radial foveation profile.
        out_size: ``(out_w, out_h)`` output dimensions.

    Returns:
        ``(sample_x, sample_y, kept)`` with shapes ``(B, out_h, out_w)``.
    """
    if focus.ndim != 2 or focus.shape[-1] != 2:
        raise ValueError(f"focus must have shape (B, 2), got {tuple(focus.shape)}")
    out_w, out_h = out_size
    dx, dy, kept_2d = _radial_offsets(
        foveation, out_size, dtype=focus.dtype, device=focus.device
    )
    sample_x = focus[:, 0].view(-1, 1, 1) + dx.unsqueeze(0)
    sample_y = focus[:, 1].view(-1, 1, 1) + dy.unsqueeze(0)
    kept = kept_2d.unsqueeze(0).expand(focus.shape[0], out_h, out_w)
    return sample_x, sample_y, kept


def focus_resize(
    images: Tensor,
    focus: Tensor,
    retention_radius: float,
    cutoff_radius: float,
    out_size: tuple[int, int],
    *,
    decay_rate: float | None = None,
) -> Tensor:
    """Apply batched foveated resize via bilinear ``grid_sample``.

    Matches ``focus-resize``'s zero-padded bilinear sampling when ``images`` is
    float (with ``align_corners=True`` matching integer pixel centers).

    Args:
        images: ``(B, C, H, W)`` float tensor.
        focus: ``(B, 2)`` focus points ``(x, y)`` in source pixel coordinates.
        retention_radius: 1:1 disk radius ``r`` in source pixels.
        cutoff_radius: Outer cutoff radius ``R`` in source pixels.
        out_size: ``(out_w, out_h)`` output dimensions.
        decay_rate: ``None`` for filling mode, or positive ``beta`` for spotlight.

    Returns:
        ``(B, C, out_h, out_w)`` foveated observations.
    """
    if images.ndim != 4:
        raise ValueError(
            f"images must have shape (B, C, H, W), got {tuple(images.shape)}"
        )
    batch, _, height, width = images.shape
    if focus.shape != (batch, 2):
        raise ValueError(
            f"focus must have shape ({batch}, 2), got {tuple(focus.shape)}"
        )
    if width < 2 or height < 2:
        raise ValueError(
            f"images spatial size must be >= (2, 2), got {(width, height)}"
        )

    foveation = _resolve_foveation(
        retention_radius, cutoff_radius, out_size, decay_rate
    )

    sample_x, sample_y, kept = build_sampling_grid(focus, foveation, out_size)
    # align_corners=True maps pixel indices [0, W-1] exactly to [-1, 1].
    norm_x = 2.0 * sample_x / (width - 1) - 1.0
    norm_y = 2.0 * sample_y / (height - 1) - 1.0
    grid = torch.stack([norm_x, norm_y], dim=-1)  # (B, out_h, out_w, 2)

    warped = F.grid_sample(
        images,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return warped * kept.to(warped.dtype).unsqueeze(1)


def focus_resize_multi(
    images: Tensor,
    focus: Tensor,
    retention_radius: float,
    cutoff_radius: float,
    out_size: tuple[int, int],
    *,
    decay_rate: float | None = None,
) -> Tensor:
    """Apply foveated resize for ``K`` focus points per image in a single ``grid_sample``.

    Avoids duplicating ``images`` across the ``K`` glimpses by packing the ``K``
    sampling grids along the height axis of a single ``grid_sample`` call.

    Args:
        images: ``(B, C, H, W)`` float tensor.
        focus: ``(B, K, 2)`` focus points ``(x, y)`` in source pixel coordinates,
            on the same device and dtype as ``images`` with ``K >= 1``.
        retention_radius: 1:1 disk radius ``r`` in source pixels.
        cutoff_radius: Outer cutoff radius ``R`` in source pixels.
        out_size: ``(out_w, out_h)`` output dimensions, at least ``(2, 2)``.
        decay_rate: ``None`` for filling mode, or positive ``beta`` for spotlight.

    Returns:
        ``(B, K, C, out_h, out_w)`` foveated observations.
    """
    if images.ndim != 4:
        raise ValueError(
            f"images must have shape (B, C, H, W), got {tuple(images.shape)}"
        )
    if not images.is_floating_point():
        raise ValueError(f"images must be a floating-point tensor, got {images.dtype}")
    batch, channels, height, width = images.shape
    if width < 2 or height < 2:
        raise ValueError(
            f"images spatial size must be >= (2, 2), got {(width, height)}"
        )
    if focus.ndim != 3 or focus.shape[0] != batch or focus.shape[2] != 2:
        raise ValueError(
            f"focus must have shape ({batch}, K, 2), got {tuple(focus.shape)}"
        )
    num_glimpses = focus.shape[1]
    if num_glimpses < 1:
        raise ValueError(
            f"focus must have at least 1 glimpse (K >= 1), got {tuple(focus.shape)}"
        )
    if not focus.is_floating_point():
        raise ValueError(f"focus must be a floating-point tensor, got {focus.dtype}")
    if focus.device != images.device or focus.dtype != images.dtype:
        raise ValueError(
            "images and focus must share device and dtype, got "
            f"images=({images.device}, {images.dtype}) and "
            f"focus=({focus.device}, {focus.dtype})"
        )

    foveation = _resolve_foveation(
        retention_radius, cutoff_radius, out_size, decay_rate
    )
    out_w, out_h = out_size
    dx, dy, kept = _radial_offsets(
        foveation, out_size, dtype=focus.dtype, device=focus.device
    )

    sample_x = focus[:, :, 0].view(batch, num_glimpses, 1, 1) + dx
    sample_y = focus[:, :, 1].view(batch, num_glimpses, 1, 1) + dy
    # align_corners=True maps pixel indices [0, W-1] exactly to [-1, 1].
    norm_x = 2.0 * sample_x / (width - 1) - 1.0
    norm_y = 2.0 * sample_y / (height - 1) - 1.0
    grid = torch.stack([norm_x, norm_y], dim=-1).reshape(
        batch, num_glimpses * out_h, out_w, 2
    )

    warped = F.grid_sample(
        images,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    warped = warped.reshape(batch, channels, num_glimpses, out_h, out_w).transpose(1, 2)
    return warped * kept.to(warped.dtype)
