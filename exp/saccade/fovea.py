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
from functools import lru_cache

import torch
from torch import Tensor
from torch.nn import functional as F

__all__ = [
    "ExponentialFoveation",
    "action_to_focus",
    "build_sampling_grid",
    "focus_resize",
    "focus_resize_multi",
    "focus_resize_variable",
    "solve_decay_rate_batch",
]

_SOLVE_ITERATIONS = 100
_KEPT_TOLERANCE = 1e-6
_CENTER_GUARD = 1e-12
_LOG_ARG_MIN = 1e-12
_RADIAL_CACHE_SIZE = 64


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


def solve_decay_rate_batch(
    retention_radius: Tensor,
    cutoff_radius: Tensor,
    out_half_diagonal: float,
    *,
    iterations: int = _SOLVE_ITERATIONS,
    validate: bool = True,
) -> Tensor:
    """Solve batched ``beta > 0`` such that ``G(cutoff_radius) == out_half_diagonal``.

    Uses fixed-iteration elementwise bisection with an analytical upper bound
    ``clamp(2.0 / target, min=1.0)`` (since ``phi(beta) < 1 / beta``), avoiding
    ``while`` loops and GPU-to-CPU synchronization inside the solver loop.

    Args:
        retention_radius: Broadcastable floating-point tensor ``r`` (``(...)``).
        cutoff_radius: Broadcastable floating-point tensor ``R`` (``(...)``).
        out_half_diagonal: Target half-diagonal radius ``rho_out > 0``.
        iterations: Number of bisection iterations (default 100).
        validate: When ``True`` (and not compiling), validate finiteness and
            ``0 <= r < out_half_diagonal < R``.

    Returns:
        Tensor of solved decay rates ``beta`` with broadcasted shape and promoted
        floating-point dtype.
    """
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}")
    if not retention_radius.is_floating_point():
        raise ValueError(
            f"retention_radius must be a floating-point tensor, got {retention_radius.dtype}"
        )
    if not cutoff_radius.is_floating_point():
        raise ValueError(
            f"cutoff_radius must be a floating-point tensor, got {cutoff_radius.dtype}"
        )
    if retention_radius.device != cutoff_radius.device:
        raise ValueError(
            "retention_radius and cutoff_radius must share device, got "
            f"{retention_radius.device} and {cutoff_radius.device}"
        )
    if validate and not (math.isfinite(out_half_diagonal) and out_half_diagonal > 0.0):
        raise ValueError(
            f"out_half_diagonal must be finite and > 0, got {out_half_diagonal}"
        )

    r, R = torch.broadcast_tensors(retention_radius, cutoff_radius)
    out_dtype = torch.promote_types(r.dtype, R.dtype)

    if validate and not torch.compiler.is_compiling():
        valid = (
            torch.isfinite(r)
            & torch.isfinite(R)
            & (r >= 0.0)
            & (r < out_half_diagonal)
            & (R > out_half_diagonal)
        )
        if not bool(valid.all()):
            raise ValueError(
                "0 <= retention_radius < out_half_diagonal < cutoff_radius "
                "with finite values required"
            )

    work_dtype = torch.float32 if r.device.type == "mps" else torch.float64
    r_w = r.to(dtype=work_dtype)
    R_w = R.to(dtype=work_dtype)
    span = R_w - r_w
    target = out_half_diagonal - r_w

    # Since 0 < target < span and phi(beta) = (1 - exp(-beta * span)) / beta < 1 / beta,
    # high = max(2 / target, 1) guarantees phi(high) < 0.5 * target < target.
    high = torch.clamp(2.0 / target, min=1.0)
    low = torch.full_like(high, 1e-8)
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        phi_mid = -torch.expm1(-mid * span) / mid
        cond = phi_mid > target
        low = torch.where(cond, mid, low)
        high = torch.where(cond, high, mid)
    return (0.5 * (low + high)).to(dtype=out_dtype)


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


def _dtype_from_key(dtype_key: str) -> torch.dtype:
    name = dtype_key.removeprefix("torch.")
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported dtype key: {dtype_key}")
    return dtype


def _build_unit_radial_grid(
    out_size: tuple[int, int],
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build ``(offset_x, offset_y, out_radius, safe_radius)`` of shape ``(out_h, out_w)``."""
    out_w, out_h = out_size
    center_x = (out_w - 1) * 0.5
    center_y = (out_h - 1) * 0.5
    with torch.no_grad():
        cols = torch.arange(out_w, dtype=dtype, device=device) - center_x
        rows = torch.arange(out_h, dtype=dtype, device=device) - center_y
        offset_y, offset_x = torch.meshgrid(rows, cols, indexing="ij")
        out_radius = torch.hypot(offset_x, offset_y)
        safe_radius = out_radius.clamp_min(_CENTER_GUARD)
    return offset_x, offset_y, out_radius, safe_radius


@lru_cache(maxsize=_RADIAL_CACHE_SIZE)
def _cached_unit_radial_grid(
    out_size: tuple[int, int],
    dtype_key: str,
    device_key: str,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return _build_unit_radial_grid(
        out_size, _dtype_from_key(dtype_key), torch.device(device_key)
    )


def _unit_radial_grid(
    out_size: tuple[int, int],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    out_w, out_h = out_size
    if out_w < 2 or out_h < 2:
        raise ValueError(f"out_size must be at least (2, 2), got {out_size}")
    if torch.compiler.is_compiling():
        return _build_unit_radial_grid(out_size, dtype, device)
    return _cached_unit_radial_grid(out_size, str(dtype), str(device))


def _build_radial_offsets(
    retention_radius: float,
    cutoff_radius: float,
    decay_rate: float,
    out_size: tuple[int, int],
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    foveation = ExponentialFoveation(
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
        decay_rate=decay_rate,
    )
    offset_x, offset_y, out_radius, safe_radius = _build_unit_radial_grid(
        out_size, dtype, device
    )
    with torch.no_grad():
        source_distance = foveation.to_source_distance(out_radius)
        radial_scale = torch.where(
            out_radius > _CENTER_GUARD,
            source_distance / safe_radius,
            torch.zeros_like(out_radius),
        )
        dx = offset_x * radial_scale
        dy = offset_y * radial_scale
        kept = source_distance <= foveation.cutoff_radius + _KEPT_TOLERANCE
    return dx, dy, kept


@lru_cache(maxsize=_RADIAL_CACHE_SIZE)
def _cached_radial_offsets(
    out_size: tuple[int, int],
    retention_radius: float,
    cutoff_radius: float,
    decay_rate: float,
    dtype_key: str,
    device_key: str,
) -> tuple[Tensor, Tensor, Tensor]:
    return _build_radial_offsets(
        retention_radius,
        cutoff_radius,
        decay_rate,
        out_size,
        _dtype_from_key(dtype_key),
        torch.device(device_key),
    )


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
    if torch.compiler.is_compiling():
        return _build_radial_offsets(
            foveation.retention_radius,
            foveation.cutoff_radius,
            foveation.decay_rate,
            out_size,
            dtype,
            device,
        )
    return _cached_radial_offsets(
        out_size,
        foveation.retention_radius,
        foveation.cutoff_radius,
        foveation.decay_rate,
        str(dtype),
        str(device),
    )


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


def _broadcast_radius_bk(
    radius: Tensor,
    batch: int,
    num_glimpses: int,
    name: str,
    *,
    device: torch.device,
) -> Tensor:
    if not radius.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor, got {radius.dtype}")
    if radius.device != device:
        raise ValueError(f"{name} must be on device {device}, got {radius.device}")
    if radius.ndim == 0:
        return radius.reshape(1, 1).expand(batch, num_glimpses)
    if radius.ndim == 1:
        if radius.shape[0] == batch:
            return radius.unsqueeze(1).expand(batch, num_glimpses)
        if radius.shape[0] == 1:
            return radius.unsqueeze(0).expand(batch, num_glimpses)
        raise ValueError(
            f"{name} with 1D shape must have length {batch} or 1, got {tuple(radius.shape)}"
        )
    if radius.ndim == 2:
        try:
            return torch.broadcast_to(radius, (batch, num_glimpses))
        except RuntimeError as exc:
            raise ValueError(
                f"{name} must be broadcastable to ({batch}, {num_glimpses}), "
                f"got {tuple(radius.shape)}"
            ) from exc
    raise ValueError(
        f"{name} must be scalar, 1D, or 2D broadcastable to ({batch}, {num_glimpses}), "
        f"got {tuple(radius.shape)}"
    )


def focus_resize_variable(
    images: Tensor,
    focus: Tensor,
    retention_radius: Tensor,
    cutoff_radius: Tensor,
    out_size: tuple[int, int],
    *,
    validate: bool = True,
) -> Tensor:
    """Apply filling-mode foveated resize with per-glimpse ``(r, R)`` in one ``grid_sample``.

    Args:
        images: ``(B, C, H, W)`` floating-point tensor.
        focus: ``(B, K, 2)`` focus points ``(x, y)`` in source pixel coordinates,
            on the same device and dtype as ``images`` with ``K >= 1``.
        retention_radius: 1:1 disk radius ``r`` tensor broadcastable to ``(B, K)``
            (scalar, ``(B,)``, ``(B, 1)``, or ``(B, K)``).
        cutoff_radius: Outer cutoff radius ``R`` tensor broadcastable to ``(B, K)``
            (scalar, ``(B,)``, ``(B, 1)``, or ``(B, K)``).
        out_size: ``(out_w, out_h)`` output dimensions, at least ``(2, 2)``.
        validate: When ``True`` (and not compiling), validate finiteness and
            ``0 <= r < out_half_diagonal < R``.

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
    out_w, out_h = out_size
    if out_w < 2 or out_h < 2:
        raise ValueError(f"out_size must be at least (2, 2), got {out_size}")

    r_bk = _broadcast_radius_bk(
        retention_radius, batch, num_glimpses, "retention_radius", device=images.device
    )
    R_bk = _broadcast_radius_bk(
        cutoff_radius, batch, num_glimpses, "cutoff_radius", device=images.device
    )

    work_dtype = (
        images.dtype
        if images.dtype in (torch.float32, torch.float64)
        else torch.float32
    )
    r_bk = r_bk.to(dtype=work_dtype)
    R_bk = R_bk.to(dtype=work_dtype)

    out_half_diag = math.hypot((out_w - 1) * 0.5, (out_h - 1) * 0.5)
    beta = solve_decay_rate_batch(r_bk, R_bk, out_half_diag, validate=validate)

    offset_x, offset_y, out_radius, safe_radius = _unit_radial_grid(
        out_size, dtype=work_dtype, device=images.device
    )

    r_4d = r_bk.unsqueeze(-1).unsqueeze(-1)
    R_4d = R_bk.unsqueeze(-1).unsqueeze(-1)
    beta_4d = beta.unsqueeze(-1).unsqueeze(-1)
    out_r = out_radius.view(1, 1, out_h, out_w)

    inner = (1.0 - beta_4d * (out_r - r_4d)).clamp_min(_LOG_ARG_MIN)
    outer = r_4d - torch.log(inner) / beta_4d
    source_distance = torch.where(out_r <= r_4d, out_r, outer)

    radial_scale = torch.where(
        out_r > _CENTER_GUARD,
        source_distance / safe_radius.view(1, 1, out_h, out_w),
        0.0,
    )
    dx = offset_x.view(1, 1, out_h, out_w) * radial_scale
    dy = offset_y.view(1, 1, out_h, out_w) * radial_scale
    kept = source_distance <= (R_4d + _KEPT_TOLERANCE)

    sample_x = focus[:, :, 0].to(dtype=work_dtype).view(batch, num_glimpses, 1, 1) + dx
    sample_y = focus[:, :, 1].to(dtype=work_dtype).view(batch, num_glimpses, 1, 1) + dy
    # align_corners=True maps pixel indices [0, W-1] exactly to [-1, 1].
    norm_x = 2.0 * sample_x / (width - 1) - 1.0
    norm_y = 2.0 * sample_y / (height - 1) - 1.0
    grid = (
        torch.stack([norm_x, norm_y], dim=-1)
        .reshape(batch, num_glimpses * out_h, out_w, 2)
        .to(dtype=images.dtype)
    )

    warped = F.grid_sample(
        images,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    warped = warped.reshape(batch, channels, num_glimpses, out_h, out_w).transpose(1, 2)
    return warped * kept.unsqueeze(2).to(warped.dtype)
