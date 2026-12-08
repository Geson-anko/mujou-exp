r"""Stage 3 World Model backbones and Action Predictor.

Contains:
- Shared spatial entry compression: ``Conv2d(d_in_pa, 128, 2, 2)`` + concat
  action ``a_t`` -> ``2050``-dim vector ``u_t``.
- ``StatefulMinGRUStack``: 4-layer residual minGRU (``d=512``) built from
  ``exp.lib.mingru.MinGRU`` and ``ResidualMinGRU``, with exact reset-aware
  ``scan`` and online ``MinGRUTrace`` wiring (``step_trace``).
- ``CausalWindowViT``: 2-block ``HybridNorm`` causal window ViT (``W=16``,
  ``width=384``) with window-local sinusoidal positions and segment isolation.
- ``ActionPredictor``: 1-block Cross-Attention predictor mapping
  ``(b, a_q, delta_t)`` to predicted PA tokens ``E_hat_q: (N, 64, target_dim)``.
"""

import math
from collections.abc import Sequence
from typing import override

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from exp.lib.mingru import MinGRU, MinGRUTrace, ResidualMinGRU, linear_scan
from exp.saccade.pa import (
    ENC_HEADS,
    ENC_WIDTH,
    INIT_STD,
    MLP_RATIO,
    PA_GRID,
    RMS_EPS,
    HybridNormBlock,
    sincos_1d,
    sincos_2d,
)

__all__ = [
    "ACTION_DIM",
    "BELIEF_DIM",
    "ENTRY_CHANNELS",
    "ENTRY_HIDDEN",
    "LAG_DIM",
    "MEM_GRID",
    "MINGRU_LAYERS",
    "PRED_HEADS",
    "PRED_WIDTH",
    "SLOT_DIM",
    "SLOT_MEM_GRID",
    "SLOT_SIGMA",
    "VIT_BLOCKS",
    "VIT_HEADS",
    "VIT_WIDTH",
    "WINDOW_LEN",
    "ActionPredictor",
    "CausalWindowViT",
    "CrossAttentionBlock",
    "RecurrentWorldModel",
    "SpatialSlotMinGRU",
    "StatefulMinGRUStack",
    "WorldModel",
    "build_world_model",
    "compress_entry",
    "encode_lag",
    "wm_loss",
]

ENTRY_CHANNELS = 128
ACTION_DIM = 2
BELIEF_DIM = 512
MINGRU_LAYERS = 4
SLOT_MEM_GRID = 4
SLOT_DIM = 64
SLOT_SIGMA = 0.4
ENTRY_HIDDEN = 512
VIT_WIDTH = ENC_WIDTH  # 384
VIT_HEADS = ENC_HEADS  # 6
VIT_BLOCKS = 2
WINDOW_LEN = 16
PRED_WIDTH = 256
PRED_HEADS = 4
MEM_GRID = 4
LAG_DIM = 64
_WM_BASE_WIDTH = 256
_SLOT_BASE_WIDTH = 64


def _apply_rms_norm(norm: nn.RMSNorm, x: Tensor) -> Tensor:
    if norm.weight is not None and x.dtype != norm.weight.dtype:
        return norm(x.to(norm.weight.dtype)).to(x.dtype)
    return norm(x)


def compress_entry(
    entry_conv: nn.Conv2d, e: Tensor, a: Tensor, grid: int = PA_GRID
) -> Tensor:
    """Compress spatial PA tokens ``(*lead, grid^2, d_in)`` via 2x2 Conv2d and
    concatenate action ``a`` ``(*lead, 2)`` -> ``(*lead, 128 * (grid/2)^2 + 2)``.
    """
    lead = e.shape[:-2]
    n_tok, d_in = e.shape[-2:]
    if n_tok != grid * grid:
        raise ValueError(f"expected {grid * grid} tokens, got {n_tok}")
    if a.shape != (*lead, ACTION_DIM):
        raise ValueError(
            f"action shape {tuple(a.shape)} does not match {(*lead, ACTION_DIM)}"
        )
    img = e.reshape(*lead, grid, grid, d_in).movedim(-1, -3)
    flat_img = img.reshape(-1, d_in, grid, grid)
    feat = entry_conv(flat_img).flatten(1).reshape(*lead, -1)
    return torch.cat([feat, a.to(feat.dtype)], dim=-1)


class StatefulMinGRUStack(nn.Module):
    """4-layer residual minGRU world model with exact mid-chunk reset support
    and ``MinGRUTrace`` eligibility trace stepping.
    """

    def __init__(
        self,
        *,
        d_in_pa: int = ENC_WIDTH,
        grid: int = PA_GRID,
        entry_channels: int = ENTRY_CHANNELS,
        action_dim: int = ACTION_DIM,
        d_model: int = BELIEF_DIM,
        layers: int = MINGRU_LAYERS,
        entry_mlp: bool = False,
        entry_hidden: int = ENTRY_HIDDEN,
        pre_norm: bool = False,
    ) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError(f"StatefulMinGRUStack requires >= 1 layer, got {layers}")
        if grid <= 0 or grid % 2 != 0:
            raise ValueError(f"grid must be a positive even integer, got {grid}")
        if entry_mlp and entry_hidden < 1:
            raise ValueError(f"entry_hidden must be >= 1, got {entry_hidden}")
        self.d_in_pa = d_in_pa
        self.grid = grid
        self.d_model = d_model
        self.layers = layers
        self.entry_hidden = entry_hidden
        self.pre_norm = pre_norm
        d_entry = entry_channels * (grid // 2) * (grid // 2) + action_dim
        self.entry_conv = nn.Conv2d(d_in_pa, entry_channels, kernel_size=2, stride=2)
        if entry_mlp:
            self.entry_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(d_entry, entry_hidden),
                nn.GELU(),
                nn.Linear(entry_hidden, entry_hidden),
                nn.GELU(),
            )
            self.first = MinGRU(entry_hidden, d_model)
        else:
            self.entry_mlp = None
            self.first = MinGRU(d_entry, d_model)
        self.rest = nn.ModuleList([ResidualMinGRU(d_model) for _ in range(layers - 1)])
        if pre_norm:
            self.norms: nn.ModuleList | None = nn.ModuleList(
                [nn.RMSNorm(d_model, eps=RMS_EPS) for _ in range(layers - 1)]
            )
            self.out_norm: nn.RMSNorm | None = nn.RMSNorm(d_model, eps=RMS_EPS)
        else:
            self.norms = None
            self.out_norm = None

    def init_state(
        self,
        batch_size: int = 1,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[Tensor, ...]:
        """Return zero recurrent state tuple of length ``layers`` each ``(batch_size, d_model)``."""
        ref = self.first.gate.weight
        dev = ref.device if device is None else torch.device(device)
        dt = ref.dtype if dtype is None else dtype
        return tuple(
            torch.zeros(batch_size, self.d_model, device=dev, dtype=dt)
            for _ in range(self.layers)
        )

    def encode_inputs(self, e_seq: Tensor, a_seq: Tensor) -> Tensor:
        """Apply shared spatial entry compression, concatenate actions ``a_seq``,
        and apply the optional 2-layer entry MLP.
        """
        u = compress_entry(self.entry_conv, e_seq, a_seq, self.grid)
        if self.entry_mlp is not None:
            u = self.entry_mlp(u)
        return u

    def scan_vectors(
        self,
        u_seq: Tensor,
        states: tuple[Tensor, ...] | None = None,
        resets: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Run exact reset-aware ``linear_scan`` over compressed inputs ``u_seq`` ``(*batch, L, d_entry)``.

        When ``resets[b, t]`` is ``True``, the recurrent state entering step ``t`` is
        zeroed in both forward and backward passes by setting ``a_t = 0``.
        """
        if u_seq.shape[-2] < 1:
            raise ValueError("scan_vectors requires sequence length >= 1")
        if states is None:
            ref = u_seq
            states = tuple(
                ref.new_zeros(*u_seq.shape[:-2], self.d_model)
                for _ in range(self.layers)
            )
        elif len(states) != self.layers:
            raise ValueError(f"expected {self.layers} states, got {len(states)}")

        g0 = torch.sigmoid(self.first.gate(u_seq))
        c0 = self.first.candidate(u_seq)
        a0 = (
            1.0 - g0
            if resets is None
            else torch.where(resets[..., None], 0.0, 1.0 - g0)
        )
        y = linear_scan(a0, g0 * c0, states[0])
        next_states: list[Tensor] = [y[..., -1, :]]

        for idx, (layer, h0) in enumerate(zip(self.rest, states[1:], strict=True)):
            assert isinstance(layer, ResidualMinGRU)
            if self.norms is not None:
                norm = self.norms[idx]
                assert isinstance(norm, nn.RMSNorm)
                y_in = _apply_rms_norm(norm, y)
            else:
                y_in = y
            z = F.gelu(y_in)
            g = torch.sigmoid(layer.cell.gate(z))
            c = layer.cell.candidate(z)
            a = (
                1.0 - g
                if resets is None
                else torch.where(resets[..., None], 0.0, 1.0 - g)
            )
            h = linear_scan(a, g * c, h0)
            y = y + h
            next_states.append(h[..., -1, :])

        if self.out_norm is not None:
            y = _apply_rms_norm(self.out_norm, y)
        return y, tuple(next_states)

    @override
    def forward(
        self,
        e_seq: Tensor,
        a_seq: Tensor,
        states: tuple[Tensor, ...] | None = None,
        resets: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        u_seq = self.encode_inputs(e_seq, a_seq)
        return self.scan_vectors(u_seq, states, resets)

    def step_forward(
        self,
        u_t: Tensor,
        states: tuple[Tensor, ...],
        reset: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Explicit single-step cell forward with optional pre-step ``reset``."""
        if len(states) != self.layers:
            raise ValueError(f"expected {self.layers} states, got {len(states)}")
        if reset is not None:
            states = tuple(torch.where(reset[..., None], 0.0, s) for s in states)
        s0 = self.first(u_t, states[0])
        y = s0
        next_states: list[Tensor] = [s0]
        for idx, (layer, h_prev) in enumerate(zip(self.rest, states[1:], strict=True)):
            assert isinstance(layer, ResidualMinGRU)
            if self.norms is not None:
                norm = self.norms[idx]
                assert isinstance(norm, nn.RMSNorm)
                y_in = _apply_rms_norm(norm, y)
            else:
                y_in = y
            h = layer.cell(F.gelu(y_in), h_prev)
            y = y + h
            next_states.append(h)
        if self.out_norm is not None:
            y = _apply_rms_norm(self.out_norm, y)
        return y, tuple(next_states)

    def make_traces(
        self, batch_shape: tuple[int, ...] = (1,)
    ) -> tuple[MinGRUTrace, ...]:
        """Construct ``MinGRUTrace`` instances for every layer in order."""
        if self.entry_mlp is not None or self.pre_norm:
            raise ValueError(
                "MinGRUTrace is not supported when entry_mlp or pre_norm is enabled"
            )
        cells: list[MinGRU] = [self.first]
        for layer in self.rest:
            assert isinstance(layer, ResidualMinGRU)
            cells.append(layer.cell)
        return tuple(MinGRUTrace(cell, batch_shape) for cell in cells)

    @torch.no_grad()
    def advance_traces(
        self,
        e_t: Tensor,
        a_t: Tensor,
        states: tuple[Tensor, ...],
        traces: Sequence[MinGRUTrace],
        reset: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]:
        """Reset-before-step ``MinGRUTrace`` update and single-step forward.

        Returns:
            ``(b_t, next_states, states_in)`` where ``states_in`` are the
            post-reset states passed into the step (needed by ``trace_grads``).
        """
        if len(states) != self.layers or len(traces) != self.layers:
            raise ValueError(
                f"expected {self.layers} states and traces, got {len(states)} and {len(traces)}"
            )
        if reset is not None:
            for trace in traces:
                trace.reset_(reset)
            states_in = tuple(torch.where(reset[..., None], 0.0, s) for s in states)
        else:
            states_in = states

        u_t = self.encode_inputs(e_t, a_t)
        traces[0].step_(u_t, states_in[0])
        y = self.first(u_t, states_in[0])
        next_states: list[Tensor] = [y]
        for trace, layer, h_prev in zip(
            traces[1:], self.rest, states_in[1:], strict=True
        ):
            assert isinstance(layer, ResidualMinGRU)
            trace.step_(F.gelu(y), h_prev)
            y_next = layer(y, h_prev)
            next_states.append(y_next - y)
            y = y_next
        return y, tuple(next_states), states_in

    def trace_grads(
        self,
        e_t: Tensor,
        a_t: Tensor,
        states_in: tuple[Tensor, ...],
        traces: Sequence[MinGRUTrace],
        delta_top: Tensor,
    ) -> list[Tensor]:
        """Propagate 1-step cross-layer spatial adjoints and read cell grads via ``MinGRUTrace``.

        Returns parameter gradients aligned 1-to-1 with ``list(self.parameters())``:
        ``[*entry_conv_grads, *layer_0_cell_grads, ..., *layer_{L-1}_cell_grads]``.
        """
        if len(states_in) != self.layers or len(traces) != self.layers:
            raise ValueError(
                f"expected {self.layers} states and traces, got {len(states_in)} and {len(traces)}"
            )
        with torch.enable_grad():
            u_t = self.encode_inputs(e_t, a_t)
            y = self.first(u_t, states_in[0].detach())
            ys: list[Tensor] = [y]
            for layer, h_prev in zip(self.rest, states_in[1:], strict=True):
                assert isinstance(layer, ResidualMinGRU)
                y = layer(y, h_prev.detach())
                ys.append(y)
            surrogate = (ys[-1] * delta_top.detach()).sum()
            entry_params = list(self.entry_conv.parameters())
            raw = torch.autograd.grad(
                surrogate, [*entry_params, *ys], materialize_grads=True
            )
        n_entry = len(entry_params)
        g_entry = list(raw[:n_entry])
        g_ys = list(raw[n_entry:])
        g_cells = [
            grad
            for trace, d_layer in zip(traces, g_ys, strict=True)
            for grad in trace.grads(d_layer)
        ]
        return [*g_entry, *g_cells]

    def step_trace(
        self,
        e_t: Tensor,
        a_t: Tensor,
        states: tuple[Tensor, ...],
        traces: Sequence[MinGRUTrace],
        reset: Tensor | None = None,
        *,
        delta_top: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...], list[Tensor] | None]:
        """Advance traces by 1 online step and optionally compute full parameter gradients."""
        b_t, next_states, states_in = self.advance_traces(
            e_t, a_t, states, traces, reset=reset
        )
        grads = (
            None
            if delta_top is None
            else self.trace_grads(e_t, a_t, states_in, traces, delta_top)
        )
        return b_t, next_states, grads


class SpatialSlotMinGRU(nn.Module):
    """Spatially slotted residual minGRU world model with gaze-localized
    Gaussian write weights and exact reset-aware ``linear_scan``.
    """

    def __init__(
        self,
        *,
        d_in_pa: int = ENC_WIDTH,
        grid: int = PA_GRID,
        entry_channels: int = ENTRY_CHANNELS,
        action_dim: int = ACTION_DIM,
        mem_grid: int = SLOT_MEM_GRID,
        d_slot: int = SLOT_DIM,
        slot_sigma: float = SLOT_SIGMA,
        entry_hidden: int = ENTRY_HIDDEN,
        layers: int = MINGRU_LAYERS,
    ) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError(f"SpatialSlotMinGRU requires >= 1 layer, got {layers}")
        if grid <= 0 or grid % 2 != 0:
            raise ValueError(f"grid must be a positive even integer, got {grid}")
        if mem_grid < 1 or d_slot < 1 or entry_hidden < 1:
            raise ValueError(
                f"mem_grid, d_slot, and entry_hidden must be >= 1, got "
                f"{(mem_grid, d_slot, entry_hidden)}"
            )
        if not (0.0 < slot_sigma < math.inf):
            raise ValueError(f"slot_sigma must be finite and > 0, got {slot_sigma!r}")
        if action_dim != ACTION_DIM:
            raise ValueError(f"action_dim must be {ACTION_DIM}, got {action_dim}")

        self.d_in_pa = d_in_pa
        self.grid = grid
        self.mem_grid = mem_grid
        self.num_slots = mem_grid * mem_grid
        self.d_slot = d_slot
        self.d_model = self.num_slots * d_slot
        self.slot_sigma = float(slot_sigma)
        self.entry_hidden = entry_hidden
        self.layers = layers

        ys, xs = torch.meshgrid(
            torch.arange(mem_grid, dtype=torch.float32),
            torch.arange(mem_grid, dtype=torch.float32),
            indexing="ij",
        )
        cx = -1.0 + (2.0 * xs + 1.0) / mem_grid
        cy = -1.0 + (2.0 * ys + 1.0) / mem_grid
        centers = torch.stack([cx, cy], dim=-1).reshape(self.num_slots, ACTION_DIM)
        self.register_buffer("slot_centers", centers, persistent=False)
        self.slot_centers: Tensor

        d_entry = entry_channels * (grid // 2) * (grid // 2) + action_dim
        self.entry_conv = nn.Conv2d(d_in_pa, entry_channels, kernel_size=2, stride=2)
        self.entry_fc = nn.Linear(d_entry, entry_hidden)
        self.slot_mix = nn.Linear(entry_hidden + 2 * action_dim, d_slot)
        self.slot_emb = nn.Parameter(torch.empty(1, 1, self.num_slots, d_slot))
        with torch.no_grad():
            nn.init.trunc_normal_(
                self.slot_emb, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD
            )

        self.first = MinGRU(d_slot, d_slot)
        self.rest = nn.ModuleList([ResidualMinGRU(d_slot) for _ in range(layers - 1)])

    def init_state(
        self,
        batch_size: int = 1,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[Tensor, ...]:
        """Return zero recurrent state tuple of length ``layers`` each ``(batch_size, M, d_slot)``."""
        ref = self.first.gate.weight
        dev = ref.device if device is None else torch.device(device)
        dt = ref.dtype if dtype is None else dtype
        return tuple(
            torch.zeros(batch_size, self.num_slots, self.d_slot, device=dev, dtype=dt)
            for _ in range(self.layers)
        )

    def encode_inputs(self, e_seq: Tensor, a_seq: Tensor) -> tuple[Tensor, Tensor]:
        """Compress spatial tokens, route per-slot relative features, and compute
        gaze-localized Gaussian write weights ``(z_in, w)``."""
        u_t = compress_entry(self.entry_conv, e_seq, a_seq, self.grid)
        u_hid = F.gelu(self.entry_fc(u_t))
        centers = self.slot_centers.to(dtype=a_seq.dtype, device=a_seq.device)
        rel_pos = a_seq[..., None, :] - centers
        w = torch.exp(
            -rel_pos.square().sum(dim=-1, keepdim=True)
            / (2.0 * self.slot_sigma * self.slot_sigma)
        )

        lead = u_hid.shape[:-1]
        u_hid_exp = u_hid[..., None, :].expand(*lead, self.num_slots, self.entry_hidden)
        centers_exp = centers.to(dtype=u_hid.dtype).expand(
            *lead, self.num_slots, ACTION_DIM
        )
        slot_in = torch.cat(
            [u_hid_exp, rel_pos.to(dtype=u_hid.dtype), centers_exp], dim=-1
        )
        emb = self.slot_emb.to(dtype=u_hid.dtype).reshape(
            *([1] * len(lead)), self.num_slots, self.d_slot
        )
        z_in = F.gelu(self.slot_mix(slot_in)) + emb
        return z_in, w

    def scan(
        self,
        z_in: Tensor,
        w: Tensor,
        states: tuple[Tensor, ...] | None = None,
        resets: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Run exact reset-aware per-slot ``linear_scan`` over ``z_in`` ``(B, T, M, d_slot)``."""
        if z_in.ndim != 4 or w.ndim != 4:
            raise ValueError(
                f"scan expects 4-D (B, T, M, D) inputs, got {tuple(z_in.shape)} and {tuple(w.shape)}"
            )
        b, length, num_slots, _ = z_in.shape
        if length < 1 or num_slots != self.num_slots:
            raise ValueError(
                f"expected length >= 1 and {self.num_slots} slots, got shape {tuple(z_in.shape)}"
            )
        state_dtype = torch.promote_types(z_in.dtype, w.dtype)
        if states is None:
            states = tuple(
                z_in.new_zeros(b, self.num_slots, self.d_slot, dtype=state_dtype)
                for _ in range(self.layers)
            )
        elif len(states) != self.layers:
            raise ValueError(f"expected {self.layers} states, got {len(states)}")

        z_seq = z_in.permute(0, 2, 1, 3)
        w_seq = w.permute(0, 2, 1, 3)
        res_mask = None if resets is None else resets[:, None, :, None]

        g0 = w_seq * torch.sigmoid(self.first.gate(z_seq))
        c0 = self.first.candidate(z_seq)
        a0 = 1.0 - g0 if res_mask is None else torch.where(res_mask, 0.0, 1.0 - g0)
        y = linear_scan(a0, g0 * c0, states[0])
        next_states: list[Tensor] = [y[:, :, -1, :]]

        for layer, h0 in zip(self.rest, states[1:], strict=True):
            assert isinstance(layer, ResidualMinGRU)
            z_l = F.gelu(y)
            g_l = w_seq * torch.sigmoid(layer.cell.gate(z_l))
            c_l = layer.cell.candidate(z_l)
            a_l = (
                1.0 - g_l if res_mask is None else torch.where(res_mask, 0.0, 1.0 - g_l)
            )
            h_l = linear_scan(a_l, g_l * c_l, h0)
            y = y + h_l
            next_states.append(h_l[:, :, -1, :])

        b_seq = y.permute(0, 2, 1, 3).reshape(b, length, self.d_model)
        return b_seq, tuple(next_states)

    @override
    def forward(
        self,
        e_seq: Tensor,
        a_seq: Tensor,
        states: tuple[Tensor, ...] | None = None,
        resets: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        z_in, w = self.encode_inputs(e_seq, a_seq)
        return self.scan(z_in, w, states, resets)

    def step_forward(
        self,
        step_in: tuple[Tensor, Tensor],
        states: tuple[Tensor, ...],
        reset: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Explicit single-step slot cell forward with optional pre-step ``reset``."""
        if len(states) != self.layers:
            raise ValueError(f"expected {self.layers} states, got {len(states)}")
        z_t, w_t = step_in
        if reset is not None:
            states = tuple(torch.where(reset[:, None, None], 0.0, s) for s in states)

        g0 = w_t * torch.sigmoid(self.first.gate(z_t))
        c0 = self.first.candidate(z_t)
        s0 = (1.0 - g0) * states[0] + g0 * c0
        y = s0
        next_states: list[Tensor] = [s0]

        for layer, h_prev in zip(self.rest, states[1:], strict=True):
            assert isinstance(layer, ResidualMinGRU)
            z_l = F.gelu(y)
            g_l = w_t * torch.sigmoid(layer.cell.gate(z_l))
            c_l = layer.cell.candidate(z_l)
            h_l = (1.0 - g_l) * h_prev + g_l * c_l
            y = y + h_l
            next_states.append(h_l)

        return y.reshape(y.shape[0], self.d_model), tuple(next_states)


class CausalWindowViT(nn.Module):
    """Control World Model: 2-layer causal window ``HybridNorm`` ViT (``W=16``)
    with window-local positional encodings and strict segment isolation.
    """

    def __init__(
        self,
        *,
        d_in_pa: int = ENC_WIDTH,
        grid: int = PA_GRID,
        entry_channels: int = ENTRY_CHANNELS,
        action_dim: int = ACTION_DIM,
        width: int = VIT_WIDTH,
        heads: int = VIT_HEADS,
        depth: int = VIT_BLOCKS,
        d_out: int = BELIEF_DIM,
        window: int = WINDOW_LEN,
    ) -> None:
        super().__init__()
        if grid <= 0 or grid % 2 != 0:
            raise ValueError(f"grid must be a positive even integer, got {grid}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.d_in_pa = d_in_pa
        self.grid = grid
        self.width = width
        self.heads = heads
        self.depth = depth
        self.d_out = d_out
        self.window = window

        d_entry = entry_channels * (grid // 2) * (grid // 2) + action_dim
        self.entry_conv = nn.Conv2d(d_in_pa, entry_channels, kernel_size=2, stride=2)
        self.in_proj = nn.Linear(d_entry, width)
        self.blocks = nn.ModuleList(
            [HybridNormBlock(width, heads) for _ in range(depth)]
        )
        self.out_proj = nn.Linear(width, d_out)

    def encode_inputs(self, e_seq: Tensor, a_seq: Tensor) -> Tensor:
        """Apply shared spatial entry compression and concatenate actions ``a_seq``."""
        return compress_entry(self.entry_conv, e_seq, a_seq, self.grid)

    @staticmethod
    def _resolve_segments(
        b: int,
        length: int,
        device: torch.device,
        segment_ids: Tensor | None,
        resets: Tensor | None,
    ) -> Tensor:
        if segment_ids is not None:
            return segment_ids
        if resets is not None:
            return resets.long().cumsum(dim=-1)
        return torch.zeros(b, length, dtype=torch.long, device=device)

    @override
    def forward(
        self,
        e_seq: Tensor,
        a_seq: Tensor,
        segment_ids: Tensor | None = None,
        resets: Tensor | None = None,
    ) -> Tensor:
        """Run causal + segment-masked ``HybridNorm`` ViT over ``e_seq`` ``(B, T, 64, d_in)``."""
        u_seq = self.encode_inputs(e_seq, a_seq)
        b, length, _ = u_seq.shape
        x = self.in_proj(u_seq)
        pos = sincos_1d(torch.arange(length, device=x.device), self.width).to(x.dtype)
        x = x + pos[None]
        segs = self._resolve_segments(b, length, x.device, segment_ids, resets)
        t_idx = torch.arange(length, device=x.device)
        diff = t_idx[:, None] - t_idx[None, :]
        causal = (diff >= 0) & (diff < self.window)
        same_seg = segs[:, :, None] == segs[:, None, :]
        attn_mask = causal[None, None, :, :] & same_seg[:, None, :, :]
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)
        return self.out_proj(x)

    def forward_windows(
        self,
        e_seq: Tensor,
        a_seq: Tensor,
        *,
        prefix_len: int = 0,
        segment_ids: Tensor | None = None,
        resets: Tensor | None = None,
    ) -> Tensor:
        """Evaluate each target step ``k in [prefix_len .. T-1]`` on its exact
        causal same-segment window ``[max(seg_start, k - W + 1) .. k]`` with
        window-local positions starting at 0, ensuring exact translation invariance.
        """
        u_seq = self.encode_inputs(e_seq, a_seq)
        b, total_len, _ = u_seq.shape
        if not 0 <= prefix_len < total_len:
            raise ValueError(
                f"prefix_len must satisfy 0 <= prefix_len < T ({total_len}), got {prefix_len}"
            )
        h_in = self.in_proj(u_seq)  # (B, T, width)
        segs = self._resolve_segments(b, total_len, h_in.device, segment_ids, resets)
        pos_table = sincos_1d(
            torch.arange(self.window, device=h_in.device), self.width
        ).to(h_in.dtype)

        # Gather fixed-length W windows for each target step k in [prefix_len .. total_len - 1].
        num_targets = total_len - prefix_len
        w_len = min(self.window, total_len)
        pad_left = max(0, w_len - 1 - prefix_len)
        h_pad = F.pad(h_in, (0, 0, pad_left, 0))
        seg_pad = F.pad(segs, (pad_left, 0), value=-1)

        k_idx = torch.arange(prefix_len, total_len, device=h_in.device) + pad_left
        offsets = torch.arange(-(w_len - 1), 1, device=h_in.device)
        win_idx = k_idx[:, None] + offsets[None, :]  # (L, w_len)

        h_win = h_pad[:, win_idx]  # (B, L, w_len, width)
        seg_win = seg_pad[:, win_idx]  # (B, L, w_len)
        target_seg = seg_win[:, :, -1:]  # (B, L, 1)
        valid_tok = (seg_win == target_seg) & (seg_win >= 0)  # (B, L, w_len)

        # Window-local positions start at 0 at max(seg_start, k - W + 1).
        local_idx = (valid_tok.long().cumsum(dim=-1) - 1).clamp(min=0)
        h_win = h_win + pos_table[local_idx]
        x = h_win.reshape(b * num_targets, w_len, self.width)
        valid_flat = valid_tok.reshape(b * num_targets, w_len)

        t_idx = torch.arange(w_len, device=h_in.device)
        causal = t_idx[:, None] >= t_idx[None, :]  # (w_len, w_len)
        attn_mask = causal[None, None, :, :] & valid_flat[:, None, None, :] | (
            ~valid_flat[:, None, :, None]
        )
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)
        last = x[:, -1].reshape(b, num_targets, self.width)
        return self.out_proj(last)


def encode_lag(delta_t: Tensor) -> Tensor:
    r"""Signed log-lag encoding $\ell = \mathrm{sign}(\Delta t)(\log_2 |\Delta t| + 1)$
    for $\Delta t \ne 0$, else $0$ (float64).
    """
    dt_f = delta_t.double()
    abs_dt = dt_f.abs().clamp(min=1.0)
    return torch.where(dt_f == 0.0, 0.0, dt_f.sign() * (abs_dt.log2() + 1.0))


class CrossAttentionBlock(nn.Module):
    """Pre-LN Transformer Decoder block: Self-Attention -> Cross-Attention -> MLP."""

    def __init__(self, dim: int = PRED_WIDTH, heads: int = PRED_HEADS) -> None:
        super().__init__()
        if dim < 1 or heads < 1 or dim % heads != 0:
            raise ValueError(f"dim {dim} must be a positive multiple of heads {heads}")
        self._heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.cross_proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, MLP_RATIO * dim)
        self.fc2 = nn.Linear(MLP_RATIO * dim, dim)

    @override
    def forward(self, x: Tensor, memory: Tensor) -> Tensor:
        n, lq, d = x.shape
        hd = d // self._heads
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(n, lq, 3, self._heads, hd)
            .permute(2, 0, 3, 1, 4)
        )
        sa = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(sa.transpose(1, 2).reshape(n, lq, d))

        lm = memory.shape[1]
        qc = self.q_proj(self.norm_q(x)).reshape(n, lq, self._heads, hd).transpose(1, 2)
        kc, vc = (
            self.kv_proj(self.norm_kv(memory))
            .reshape(n, lm, 2, self._heads, hd)
            .permute(2, 0, 3, 1, 4)
        )
        ca = F.scaled_dot_product_attention(qc, kc, vc)
        x = x + self.cross_proj(ca.transpose(1, 2).reshape(n, lq, d))

        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class ActionPredictor(nn.Module):
    """1-block Cross-Attention predictor mapping ``(b, a_q, delta_t)`` to
    predicted PA spatial tokens ``(N, 64, target_dim)``.
    """

    def __init__(
        self,
        *,
        d_belief: int = BELIEF_DIM,
        width: int = PRED_WIDTH,
        heads: int = PRED_HEADS,
        depth: int = 1,
        target_dim: int = ENC_WIDTH,
        grid: int = PA_GRID,
        mem_grid: int = MEM_GRID,
        slot_dim: int | None = None,
        lag_dim: int = LAG_DIM,
        action_dim: int = ACTION_DIM,
        param: str = "mup",
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"ActionPredictor requires depth >= 1, got {depth}")
        if param not in ("mup", "sp"):
            raise ValueError(f"param must be 'mup' or 'sp', got {param!r}")
        self.d_belief = d_belief
        self.width = width
        self.depth = depth
        self.target_dim = target_dim
        self.mem_slots = mem_grid * mem_grid
        self.slot_dim = slot_dim
        self.num_queries = grid * grid
        self.lag_dim = lag_dim

        if slot_dim is not None:
            if slot_dim < 1:
                raise ValueError(f"slot_dim must be >= 1, got {slot_dim}")
            if d_belief != self.mem_slots * slot_dim:
                raise ValueError(
                    f"d_belief ({d_belief}) must equal mem_slots * slot_dim "
                    f"({self.mem_slots} * {slot_dim} = {self.mem_slots * slot_dim})"
                )
            self.mem_proj = nn.Linear(slot_dim, width)
        else:
            self.mem_proj = nn.Linear(d_belief, self.mem_slots * width)
        self.register_buffer(
            "mem_pos", sincos_2d((mem_grid, mem_grid), width), persistent=False
        )
        self.mem_pos: Tensor

        self.query_base = nn.Parameter(torch.empty(1, self.num_queries, width))
        self.register_buffer(
            "query_pos", sincos_2d((grid, grid), width), persistent=False
        )
        self.query_pos: Tensor

        self.cond_mlp = nn.Sequential(
            nn.Linear(action_dim + lag_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.block = CrossAttentionBlock(width, heads)
        self.extra_blocks = nn.ModuleList(
            [CrossAttentionBlock(width, heads) for _ in range(depth - 1)]
        )
        self.norm_out = nn.LayerNorm(width)
        self.out = nn.Linear(width, target_dim)
        self._init_weights(param=param)

    def _init_weights(self, param: str = "mup") -> None:
        if self.slot_dim is not None:
            k_wm = self.slot_dim / _SLOT_BASE_WIDTH
        else:
            k_wm = self.d_belief / _WM_BASE_WIDTH
        k_pred = self.width / _WM_BASE_WIDTH
        mup_scale = k_pred**-0.5 if param == "mup" else 1.0
        with torch.no_grad():
            for mod in self.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.trunc_normal_(
                        mod.weight, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD
                    )
                    nn.init.zeros_(mod.bias)
                elif isinstance(mod, nn.LayerNorm):
                    nn.init.ones_(mod.weight)
                    nn.init.zeros_(mod.bias)
            if mup_scale != 1.0:
                cond2 = self.cond_mlp[2]
                assert isinstance(cond2, nn.Linear)
                cond2.weight.mul_(mup_scale)
                for blk in (self.block, *self.extra_blocks):
                    for mod in blk.modules():
                        if isinstance(mod, nn.Linear):
                            mod.weight.mul_(mup_scale)
            nn.init.trunc_normal_(
                self.query_base, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD
            )
            out_std = (1.0 / math.sqrt(self.width)) * mup_scale
            nn.init.trunc_normal_(
                self.out.weight, std=out_std, a=-2 * out_std, b=2 * out_std
            )
            mem_std = INIT_STD * (k_wm**-0.5)
            nn.init.trunc_normal_(
                self.mem_proj.weight, std=mem_std, a=-2 * mem_std, b=2 * mem_std
            )

    @override
    def forward(self, b: Tensor, a_q: Tensor, delta_t: Tensor) -> Tensor:
        n = b.shape[0]
        if self.slot_dim is not None:
            mem = self.mem_proj(b.reshape(n, self.mem_slots, self.slot_dim))
        else:
            mem = self.mem_proj(b).reshape(n, self.mem_slots, self.width)
        mem = mem + self.mem_pos.to(mem.dtype)
        lag_emb = sincos_1d(encode_lag(delta_t), self.lag_dim).to(
            dtype=b.dtype, device=b.device
        )
        cond = self.cond_mlp(torch.cat([a_q.to(b.dtype), lag_emb], dim=-1))
        q = self.query_base.to(b.dtype) + self.query_pos.to(b.dtype) + cond[:, None, :]
        x = self.block(q, mem)
        for block in self.extra_blocks:
            x = block(x, mem)
        return self.out(self.norm_out(x))


def _init_mingru_stack(wm: StatefulMinGRUStack, param: str = "mup") -> None:
    if param not in ("mup", "sp"):
        raise ValueError(f"param must be 'mup' or 'sp', got {param!r}")
    mup = param == "mup"
    k_wm = wm.d_model / _WM_BASE_WIDTH
    k_entry = wm.entry_hidden / _WM_BASE_WIDTH
    entry_scale = k_entry**-0.5 if mup else 1.0
    wm_scale = k_wm**-0.5 if mup else 1.0
    with torch.no_grad():
        if wm.entry_mlp is not None:
            lin0 = wm.entry_mlp[0]
            lin2 = wm.entry_mlp[2]
            assert isinstance(lin0, nn.Linear) and isinstance(lin2, nn.Linear)
            nn.init.trunc_normal_(
                lin0.weight, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD
            )
            if lin0.bias is not None:
                nn.init.zeros_(lin0.bias)
            std2 = INIT_STD * entry_scale
            nn.init.trunc_normal_(lin2.weight, std=std2, a=-2 * std2, b=2 * std2)
            if lin2.bias is not None:
                nn.init.zeros_(lin2.bias)
        first_std = INIT_STD * entry_scale if wm.entry_mlp is not None else INIT_STD
        for lin in (wm.first.gate, wm.first.candidate):
            nn.init.trunc_normal_(
                lin.weight, std=first_std, a=-2 * first_std, b=2 * first_std
            )
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)
        rest_std = INIT_STD * wm_scale
        for layer in wm.rest:
            assert isinstance(layer, ResidualMinGRU)
            for lin in (layer.cell.gate, layer.cell.candidate):
                nn.init.trunc_normal_(
                    lin.weight, std=rest_std, a=-2 * rest_std, b=2 * rest_std
                )
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
        if wm.norms is not None:
            for norm in wm.norms:
                assert isinstance(norm, nn.RMSNorm)
                if norm.weight is not None:
                    nn.init.ones_(norm.weight)
        if wm.out_norm is not None and wm.out_norm.weight is not None:
            nn.init.ones_(wm.out_norm.weight)


def _init_window_vit(vit: CausalWindowViT, *, param: str = "mup") -> None:
    k = vit.width / _WM_BASE_WIDTH
    mup_scale = k**-0.5 if param == "mup" and k != 1.0 else 1.0
    with torch.no_grad():
        for block in vit.blocks:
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
        out_std = (1.0 / math.sqrt(vit.width)) * mup_scale
        nn.init.trunc_normal_(
            vit.out_proj.weight, std=out_std, a=-2 * out_std, b=2 * out_std
        )
        nn.init.zeros_(vit.out_proj.bias)


type RecurrentWorldModel = StatefulMinGRUStack | SpatialSlotMinGRU
type WorldModel = RecurrentWorldModel | CausalWindowViT


def build_world_model(
    backbone: str = "mingru",
    *,
    seed: int = 0,
    device: str = "cpu",
    d_in_pa: int = ENC_WIDTH,
    d_belief: int | None = None,
    target_dim: int | None = None,
    window: int = WINDOW_LEN,
    mem_grid: int = SLOT_MEM_GRID,
    d_slot: int = SLOT_DIM,
    slot_sigma: float = SLOT_SIGMA,
    entry_hidden: int = ENTRY_HIDDEN,
    entry_mlp: bool = False,
    pre_norm: bool = False,
    layers: int = MINGRU_LAYERS,
    act_pred_width: int = PRED_WIDTH,
    act_pred_heads: int = PRED_HEADS,
    act_pred_depth: int = 1,
    param: str = "mup",
) -> tuple[WorldModel, ActionPredictor]:
    """Build ``(world_model, action_predictor)`` deterministically on CPU and move to ``device``."""
    if backbone not in ("mingru", "spatial_slot", "window_vit"):
        raise ValueError(
            f"backbone must be 'mingru', 'spatial_slot', or 'window_vit', got {backbone!r}"
        )
    tgt_dim = d_in_pa if target_dim is None else target_dim
    eff_belief = (
        (mem_grid * mem_grid * d_slot if backbone == "spatial_slot" else BELIEF_DIM)
        if d_belief is None
        else d_belief
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        wm: WorldModel
        if backbone == "mingru":
            wm = StatefulMinGRUStack(
                d_in_pa=d_in_pa,
                d_model=eff_belief,
                layers=layers,
                entry_mlp=entry_mlp,
                entry_hidden=entry_hidden,
                pre_norm=pre_norm,
            )
            if entry_mlp or pre_norm:
                _init_mingru_stack(wm, param=param)
            slot_dim: int | None = None
            pred_mem_grid = MEM_GRID
        elif backbone == "spatial_slot":
            wm = SpatialSlotMinGRU(
                d_in_pa=d_in_pa,
                mem_grid=mem_grid,
                d_slot=d_slot,
                slot_sigma=slot_sigma,
                entry_hidden=entry_hidden,
                layers=layers,
            )
            if eff_belief != wm.d_model:
                raise ValueError(
                    f"d_belief ({eff_belief}) must equal mem_grid**2 * d_slot ({wm.d_model})"
                )
            slot_dim = d_slot
            pred_mem_grid = mem_grid
        else:
            wm = CausalWindowViT(d_in_pa=d_in_pa, d_out=eff_belief, window=window)
            _init_window_vit(wm, param=param)
            slot_dim = None
            pred_mem_grid = MEM_GRID
        torch.manual_seed(seed + 37)
        predictor = ActionPredictor(
            d_belief=eff_belief,
            width=act_pred_width,
            heads=act_pred_heads,
            depth=act_pred_depth,
            target_dim=tgt_dim,
            mem_grid=pred_mem_grid,
            slot_dim=slot_dim,
            param=param,
        )
    return wm.to(device), predictor.to(device)


def wm_loss(pred: Tensor, target: Tensor, valid: Tensor | None = None) -> Tensor:
    """Mean squared error over valid query rows against detached ``target``."""
    tgt = target.detach()
    if valid is None:
        return (pred - tgt).square().mean()
    diff = torch.where(valid[:, None, None], pred - tgt, 0.0)
    per = diff.square().mean((-2, -1))
    n_valid = valid.sum()
    return per.sum() / n_valid.clamp(min=1)
