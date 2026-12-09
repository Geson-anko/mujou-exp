r"""5-node local asynchronous PC-ALM network (``SaccadePC``) and exact BP reference
(``bp_chunk_step``) for ``exp/saccade``.

Topology (strictly local ports, zero cross-stage credit)::

    SaccadeInput (period)
       │ Port: SaccadeSample -> SaccadeActivity
       ▼
    VAENode (tau, learn_interval)  [unidirectional next -> PAEncoderNode]
       │ Port: VAETokens (y_t detached (L, 64, 32), pa_hidden, ...)
       ▼
    PAEncoderNode (tau, learn_interval)
       ├── MultiPort (PC-ALM): PAActivity <-> g_pa (L, 64, 384) ──► PAPredictorNode
       └── Port (unidirectional, zero credit): PAFullTokens (E_t detached) ──► WorldModelNode
    WorldModelNode (tau, learn_interval)
       └── MultiPort (PC-ALM): WMActivity <-> g_wm (1, L, 512) ──► ActionPredictorNode

Also supports ``no_pa`` mode (``pa_encoder=None, pa_predictor=None``, connecting
``VAENode.next -> WorldModelNode.prev`` directly), both ``StatefulMinGRUStack``
(``scan`` and online ``MinGRUTrace``) and ``CausalWindowViT`` backbones, and
``bf16`` autocast / ``torch.compile`` with main-thread sequential warmup.
"""

import importlib
import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, TypedDict, override

import mujou.pc as pc
import torch
from mujou.pc.msg import rows
from mujou.pc.optim import BoundOptimizer, Optimizer
from mujou.time import Timestamp
from mujou.types import Device
from torch import Tensor

import mujou
from exp.lib.elbo import LEVELS, gauss_kl, gauss_nll
from exp.lib.mingru import MinGRUTrace, triton_scan
from exp.saccade.pa import (
    PA_GRID,
    PRECISIONS,
    PAEncoder,
    PAPredictor,
    encode_full,
)
from exp.saccade.stream import S_MAX, SaccadeChunk
from exp.saccade.vae import PatchVAE, merge
from exp.saccade.world_model import (
    ACTION_DIM,
    ActionPredictor,
    CausalWindowViT,
    RecurrentWorldModel,
    SpatialSlotMinGRU,
    StatefulMinGRUStack,
    WorldModel,
    wm_loss,
)
from mujou import DictSpec, MultiPort, Node, Port, Stateful, TensorSpec, TimestampSpec

__all__ = [
    "HOPS",
    "STEPS_PER_BATCH",
    "ActionPredictorNode",
    "BPState",
    "PAEncoderNode",
    "PAPredictorNode",
    "SaccadeInput",
    "SaccadePC",
    "VAENode",
    "WorldModelNode",
    "bp_chunk_step",
    "chunk_to_sample",
    "default_tau",
]

HOPS = 4  # inp -> vae -> pa_enc -> wm -> act_pred
STEPS_PER_BATCH = 6  # steps 1..5 deliver credit & relax; step 6 relaxes & learns
_SCALAR = TensorSpec(())
_INT_SCALAR = TensorSpec((), torch.int64)


def default_tau() -> pc.TimeConstants:
    """Default PC-ALM time constants (``period = 2 ms``, exact 1-step relaxation)."""
    return pc.TimeConstants(h=4e-3, lam=2e-3, r=4e-3)


def _count(valid: Tensor, like: Tensor) -> tuple[Tensor, Tensor]:
    n = valid.to(like.dtype).sum()
    return n, len(valid) / n.clamp(min=1)


def _autocast_ctx(device: torch.device, amp_bf16: bool) -> Any:
    return (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if amp_bf16
        else nullcontext()
    )


def _prepare_compile_runtime(device: torch.device) -> None:
    """Configure single-process Inductor compilation and pre-import Triton on the
    main thread before ``mujou`` spawns background worker threads."""
    import torch._inductor.config as inductor_cfg

    inductor_cfg.compile_threads = 1
    if device.type == "cuda":
        try:
            importlib.import_module("triton")
        except ImportError:
            pass


# -- stateful containers for WorldModelNode & BPState ---------------------------


class _StateTuple(Stateful):
    """Stateful tuple of recurrent tensors updated in place on commit."""

    def __init__(self, tensors: tuple[Tensor, ...]) -> None:
        self.tensors: tuple[Tensor, ...] = tuple(t.detach() for t in tensors)

    def set_(self, tensors: tuple[Tensor, ...]) -> None:
        with torch.no_grad():
            for dst, src in zip(self.tensors, tensors, strict=True):
                dst.copy_(src)

    @override
    def state_dict(self) -> list[Tensor]:
        return list(self.tensors)

    @override
    def load_state_dict(self, state: Sequence[Tensor], /) -> None:
        with torch.no_grad():
            for dst, src in zip(self.tensors, state, strict=True):
                dst.copy_(src)


class _TraceList(Stateful):
    """Stateful sequence of ``MinGRUTrace`` objects."""

    def __init__(self, traces: tuple[MinGRUTrace, ...]) -> None:
        self.traces = traces

    @override
    def state_dict(self) -> list[dict[str, Tensor]]:
        return [t.state_dict() for t in self.traces]

    @override
    def load_state_dict(self, state: Sequence[Mapping[str, Tensor]], /) -> None:
        for trace, saved in zip(self.traces, state, strict=True):
            trace.load_state_dict(saved)


class _HistoryRing(Stateful):
    """Fixed-capacity FIFO history ring ``(b, a, e, seg)`` on the node's device."""

    def __init__(
        self,
        capacity: int,
        *,
        d_belief: int,
        n_tok: int,
        d_in_pa: int,
        dtype: torch.dtype,
        device: torch.device,
        batch_size: int = 1,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"ring capacity must be >= 1, got {capacity}")
        if batch_size < 1:
            raise ValueError(f"ring batch_size must be >= 1, got {batch_size}")
        self.capacity = capacity
        self.batch_size = batch_size
        lead: tuple[int, ...] = () if batch_size == 1 else (batch_size,)
        self.b = torch.zeros(*lead, capacity, d_belief, dtype=dtype, device=device)
        self.a = torch.zeros(*lead, capacity, ACTION_DIM, dtype=dtype, device=device)
        self.e = torch.zeros(
            *lead, capacity, n_tok, d_in_pa, dtype=dtype, device=device
        )
        self.seg = torch.full((*lead, capacity), -1, dtype=torch.long, device=device)
        self.length = torch.zeros((), dtype=torch.long)

    @property
    def cur_len(self) -> int:
        return int(self.length.item())

    def append_(
        self, b_seq: Tensor, a_seq: Tensor, e_seq: Tensor, seg_seq: Tensor
    ) -> None:
        """Append ``L`` steps ``(L, ...)`` (or ``(B, L, ...)``) to the fixed-capacity ring."""
        if self.batch_size == 1:
            if b_seq.ndim == 3:
                if b_seq.shape[0] != 1:
                    raise ValueError(f"expected batch_size=1, got {b_seq.shape[0]}")
                b_seq = b_seq[0]
                a_seq = a_seq[0]
                e_seq = e_seq[0]
                seg_seq = seg_seq[0]
            n_new = b_seq.shape[0]
            cap = self.capacity
            cur = self.cur_len
            with torch.no_grad():
                if n_new >= cap:
                    self.b.copy_(b_seq[-cap:])
                    self.a.copy_(a_seq[-cap:])
                    self.e.copy_(e_seq[-cap:])
                    self.seg.copy_(seg_seq[-cap:])
                    self.length.fill_(cap)
                    return
                keep = min(cur, cap - n_new)
                if keep > 0:
                    start = cur - keep
                    self.b[:keep].copy_(self.b[start:cur].clone())
                    self.a[:keep].copy_(self.a[start:cur].clone())
                    self.e[:keep].copy_(self.e[start:cur].clone())
                    self.seg[:keep].copy_(self.seg[start:cur].clone())
                end = keep + n_new
                self.b[keep:end].copy_(b_seq)
                self.a[keep:end].copy_(a_seq)
                self.e[keep:end].copy_(e_seq)
                self.seg[keep:end].copy_(seg_seq)
                self.length.fill_(end)
            return

        if b_seq.ndim != 3 or b_seq.shape[0] != self.batch_size:
            raise ValueError(
                f"expected ({self.batch_size}, L, ...) inputs, got {tuple(b_seq.shape)}"
            )
        n_new = b_seq.shape[1]
        cap = self.capacity
        cur = self.cur_len
        with torch.no_grad():
            if n_new >= cap:
                self.b.copy_(b_seq[:, -cap:])
                self.a.copy_(a_seq[:, -cap:])
                self.e.copy_(e_seq[:, -cap:])
                self.seg.copy_(seg_seq[:, -cap:])
                self.length.fill_(cap)
                return
            keep = min(cur, cap - n_new)
            if keep > 0:
                start = cur - keep
                self.b[:, :keep].copy_(self.b[:, start:cur].clone())
                self.a[:, :keep].copy_(self.a[:, start:cur].clone())
                self.e[:, :keep].copy_(self.e[:, start:cur].clone())
                self.seg[:, :keep].copy_(self.seg[:, start:cur].clone())
            end = keep + n_new
            self.b[:, keep:end].copy_(b_seq)
            self.a[:, keep:end].copy_(a_seq)
            self.e[:, keep:end].copy_(e_seq)
            self.seg[:, keep:end].copy_(seg_seq)
            self.length.fill_(end)

    @override
    def state_dict(self) -> dict[str, Any]:
        return {
            "b": self.b,
            "a": self.a,
            "e": self.e,
            "seg": self.seg,
            "length": self.length,
        }

    @override
    def load_state_dict(self, state: Mapping[str, Any], /) -> None:
        with torch.no_grad():
            self.b.copy_(state["b"])
            self.a.copy_(state["a"])
            self.e.copy_(state["e"])
            self.seg.copy_(state["seg"])
            self.length.copy_(state["length"])


# -- message specs --------------------------------------------------------------


class SaccadeSample(TypedDict):
    obs: Tensor
    u: Tensor
    eps: Tensor
    pa_hidden: Tensor
    a: Tensor
    reset: Tensor
    seg_id: Tensor
    query_valid: Tensor
    src_offset: Tensor
    tgt_offset: Tensor
    delta_t: Tensor
    target_action: Tensor
    mask: Tensor


class SaccadeActivity(TypedDict):
    obs: Tensor
    u: Tensor
    eps: Tensor
    pa_hidden: Tensor
    a: Tensor
    reset: Tensor
    seg_id: Tensor
    query_valid: Tensor
    src_offset: Tensor
    tgt_offset: Tensor
    delta_t: Tensor
    target_action: Tensor
    mask: Tensor
    time: Timestamp


class VAETokens(TypedDict):
    tokens: Tensor
    pa_hidden: Tensor
    a: Tensor
    reset: Tensor
    seg_id: Tensor
    query_valid: Tensor
    src_offset: Tensor
    tgt_offset: Tensor
    delta_t: Tensor
    target_action: Tensor
    mask: Tensor
    time: Timestamp


class PAActivity(TypedDict):
    h: Tensor
    y: Tensor
    hidden: Tensor
    mask: Tensor
    time: Timestamp


class PAFullTokens(TypedDict):
    tokens: Tensor
    a: Tensor
    reset: Tensor
    seg_id: Tensor
    query_valid: Tensor
    src_offset: Tensor
    tgt_offset: Tensor
    delta_t: Tensor
    target_action: Tensor
    mask: Tensor
    time: Timestamp


class WMActivity(TypedDict):
    b_seq: Tensor
    b_hist: Tensor
    src_idx: Tensor
    e_tgt: Tensor
    a_q: Tensor
    delta_t: Tensor
    query_valid: Tensor
    time: Timestamp


class VAEStats(TypedDict):
    elbo: Tensor
    nll: Tensor
    kl: Tensor
    sq: Tensor
    log_sigma: Tensor
    time: Timestamp


class PAStats(TypedDict):
    loss: Tensor
    time: Timestamp


class WMStats(TypedDict):
    loss: Tensor
    n_valid: Tensor
    time: Timestamp


VAE_STATS = DictSpec(
    VAEStats,
    elbo=_SCALAR,
    nll=_SCALAR,
    kl=_SCALAR,
    sq=_SCALAR,
    log_sigma=_SCALAR,
    time=TimestampSpec(),
)
PA_STATS = DictSpec(PAStats, loss=_SCALAR, time=TimestampSpec())
WM_STATS = DictSpec(WMStats, loss=_SCALAR, n_valid=_INT_SCALAR, time=TimestampSpec())


def chunk_to_sample(
    chunk: SaccadeChunk,
    *,
    u: Tensor,
    eps: Tensor,
    pa_hidden: Tensor,
    dtype: torch.dtype = torch.float32,
    mask: Tensor | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Tensor]:
    """Convert a ``SaccadeChunk`` plus Stage 1/2 noise & mask tensors into a
    sample dict accepted by both ``SaccadePC.prev`` and ``bp_chunk_step``."""
    dev = torch.device(device)
    length = chunk.obs.shape[0]
    m = (
        torch.ones(length, dtype=torch.bool, device=dev)
        if mask is None
        else mask.to(dev)
    )
    return {
        "obs": chunk.obs.to(dev),
        "u": u.to(device=dev, dtype=dtype),
        "eps": eps.to(device=dev, dtype=dtype),
        "pa_hidden": pa_hidden.to(device=dev, dtype=torch.bool),
        "a": chunk.action.to(device=dev, dtype=dtype),
        "reset": chunk.reset.to(device=dev, dtype=torch.bool),
        "seg_id": chunk.seg_id.to(device=dev, dtype=torch.long),
        "query_valid": chunk.query_valid.to(device=dev, dtype=torch.bool),
        "src_offset": chunk.src_offset.to(device=dev, dtype=torch.long),
        "tgt_offset": chunk.tgt_offset.to(device=dev, dtype=torch.long),
        "delta_t": chunk.delta_t.to(device=dev, dtype=torch.long),
        "target_action": chunk.target_action.to(device=dev, dtype=dtype),
        "mask": m,
    }


# -- compiled-friendly stateless module wrappers --------------------------------


def _vae_posterior(vae: PatchVAE, x: Tensor) -> tuple[Tensor, Tensor]:
    return vae.posterior(x)


def _vae_decode(vae: PatchVAE, z: Tensor) -> Tensor:
    return vae.decode(z)


def _pa_encode(encoder: PAEncoder, tokens: Tensor, hidden: Tensor | None) -> Tensor:
    return encoder(tokens, hidden)


def _pa_predict(predictor: PAPredictor, h_ctx: Tensor, hidden: Tensor) -> Tensor:
    return predictor(h_ctx, hidden)


def _wm_mingru_scan(
    wm: RecurrentWorldModel,
    e_seq: Tensor,
    a_seq: Tensor,
    states: tuple[Tensor, ...],
    resets: Tensor,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    return wm(e_seq, a_seq, states, resets)


def _wm_window_vit(
    wm: CausalWindowViT,
    e_full: Tensor,
    a_full: Tensor,
    seg_full: Tensor,
    prefix_len: int,
) -> Tensor:
    return wm.forward_windows(
        e_full, a_full, prefix_len=prefix_len, segment_ids=seg_full
    )


def _act_predict(
    pred: ActionPredictor, b_q: Tensor, a_q: Tensor, delta_t: Tensor
) -> Tensor:
    return pred(b_q, a_q, delta_t)


# -- helper math shared by WorldModelNode and bp_chunk_step ---------------------


def _resolve_queries(
    ring: _HistoryRing,
    e_chunk: Tensor,
    src_offset: Tensor,
    tgt_offset: Tensor,
    query_valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Gather ``(b_hist, src_idx, e_tgt)`` from ``ring`` and current chunk ``e_chunk``.

    Shapes:
        e_chunk: ``(L, 64, d_in_pa)``
        src_offset, tgt_offset, query_valid: ``(L,)``
    Returns:
        b_hist: ``(L, d_belief)`` detached historical belief for ``src_idx < 0``
        src_idx: ``(L,)`` int64 chunk-relative index ``k - src_offset[k]``
        e_tgt: ``(L, 64, d_in_pa)`` detached target tokens
    """
    length = e_chunk.shape[0]
    dev = e_chunk.device
    k_idx = torch.arange(length, device=dev, dtype=torch.long)
    src_idx = k_idx - src_offset
    tgt_idx = k_idx - tgt_offset
    ring_len = ring.cur_len

    if bool((query_valid & (src_idx < -ring_len)).any()):
        raise ValueError(
            f"query src_offset exceeds available ring history (ring_len={ring_len})"
        )
    if bool((query_valid & (tgt_idx < -ring_len)).any()):
        raise ValueError(
            f"query tgt_offset exceeds available ring history (ring_len={ring_len})"
        )

    cap = ring.capacity
    src_ring_pos = (ring_len + src_idx).clamp(0, cap - 1)
    use_b_hist = query_valid & (src_idx < 0)
    b_hist = torch.where(use_b_hist[:, None], ring.b[src_ring_pos], 0.0)

    e_from_chunk = e_chunk.detach()[tgt_idx.clamp(min=0)]
    tgt_ring_pos = (ring_len + tgt_idx).clamp(0, cap - 1)
    e_from_ring = ring.e[tgt_ring_pos]
    e_tgt = torch.where(
        query_valid[:, None, None],
        torch.where((tgt_idx >= 0)[:, None, None], e_from_chunk, e_from_ring),
        0.0,
    )
    return b_hist, src_idx, e_tgt


def _assemble_window_vit_inputs(
    ring: _HistoryRing,
    e_chunk: Tensor,
    a_chunk: Tensor,
    seg_chunk: Tensor,
    window: int,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Assemble fixed-length ``(1, (window - 1) + L, ...)`` window-ViT inputs by
    left-padding any missing history slots with ``seg_id = -1`` so compiled graphs
    always observe static tensor shapes."""
    prefix_cap = window - 1
    if prefix_cap == 0:
        return e_chunk[None], a_chunk[None], seg_chunk[None], 0

    avail = min(ring.cur_len, prefix_cap)
    pad = prefix_cap - avail
    dev = e_chunk.device
    dt = e_chunk.dtype
    e_parts: list[Tensor] = []
    a_parts: list[Tensor] = []
    s_parts: list[Tensor] = []
    if pad > 0:
        e_parts.append(torch.zeros(pad, *e_chunk.shape[1:], dtype=dt, device=dev))
        a_parts.append(torch.zeros(pad, ACTION_DIM, dtype=dt, device=dev))
        s_parts.append(torch.full((pad,), -1, dtype=torch.long, device=dev))
    if avail > 0:
        start = ring.cur_len - avail
        e_parts.append(ring.e[start : ring.cur_len])
        a_parts.append(ring.a[start : ring.cur_len])
        s_parts.append(ring.seg[start : ring.cur_len])
    e_parts.append(e_chunk)
    a_parts.append(a_chunk)
    s_parts.append(seg_chunk)
    return (
        torch.cat(e_parts, dim=0)[None],
        torch.cat(a_parts, dim=0)[None],
        torch.cat(s_parts, dim=0)[None],
        prefix_cap,
    )


def _resolve_queries_batched(
    ring: _HistoryRing,
    e_chunk: Tensor,
    src_offset: Tensor,
    tgt_offset: Tensor,
    query_valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Batched ``(B_img, L, ...)`` counterpart of ``_resolve_queries``."""
    b_img, length = e_chunk.shape[:2]
    dev = e_chunk.device
    k_idx = torch.arange(length, device=dev, dtype=torch.long)[None, :]
    src_idx = k_idx - src_offset
    tgt_idx = k_idx - tgt_offset
    ring_len = ring.cur_len

    if bool((query_valid & (src_idx < -ring_len)).any()):
        raise ValueError(
            f"query src_offset exceeds available ring history (ring_len={ring_len})"
        )
    if bool((query_valid & (tgt_idx < -ring_len)).any()):
        raise ValueError(
            f"query tgt_offset exceeds available ring history (ring_len={ring_len})"
        )

    cap = ring.capacity
    ring_b = ring.b[None] if ring.b.ndim == 2 else ring.b
    ring_e = ring.e[None] if ring.e.ndim == 3 else ring.e
    b_idx = torch.arange(b_img, device=dev, dtype=torch.long)[:, None]

    src_ring_pos = (ring_len + src_idx).clamp(0, cap - 1)
    use_b_hist = query_valid & (src_idx < 0)
    b_hist = torch.where(use_b_hist[:, :, None], ring_b[b_idx, src_ring_pos], 0.0)

    e_from_chunk = e_chunk.detach()[b_idx, tgt_idx.clamp(min=0)]
    tgt_ring_pos = (ring_len + tgt_idx).clamp(0, cap - 1)
    e_from_ring = ring_e[b_idx, tgt_ring_pos]
    e_tgt = torch.where(
        query_valid[:, :, None, None],
        torch.where((tgt_idx >= 0)[:, :, None, None], e_from_chunk, e_from_ring),
        0.0,
    )
    return b_hist, src_idx, e_tgt


def _assemble_window_vit_inputs_batched(
    ring: _HistoryRing,
    e_chunk: Tensor,
    a_chunk: Tensor,
    seg_chunk: Tensor,
    window: int,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Batched ``(B_img, (window - 1) + L, ...)`` assembly for ``CausalWindowViT``."""
    b_img = e_chunk.shape[0]
    prefix_cap = window - 1
    if prefix_cap == 0:
        return e_chunk, a_chunk, seg_chunk, 0

    avail = min(ring.cur_len, prefix_cap)
    pad = prefix_cap - avail
    dev = e_chunk.device
    dt = e_chunk.dtype
    e_parts: list[Tensor] = []
    a_parts: list[Tensor] = []
    s_parts: list[Tensor] = []
    if pad > 0:
        e_parts.append(
            torch.zeros(b_img, pad, *e_chunk.shape[2:], dtype=dt, device=dev)
        )
        a_parts.append(torch.zeros(b_img, pad, ACTION_DIM, dtype=dt, device=dev))
        s_parts.append(torch.full((b_img, pad), -1, dtype=torch.long, device=dev))
    if avail > 0:
        start = ring.cur_len - avail
        ring_e = ring.e[None] if ring.e.ndim == 3 else ring.e
        ring_a = ring.a[None] if ring.a.ndim == 2 else ring.a
        ring_seg = ring.seg[None] if ring.seg.ndim == 1 else ring.seg
        e_parts.append(ring_e[:, start : ring.cur_len])
        a_parts.append(ring_a[:, start : ring.cur_len])
        s_parts.append(ring_seg[:, start : ring.cur_len])
    e_parts.append(e_chunk)
    a_parts.append(a_chunk)
    s_parts.append(seg_chunk)
    return (
        torch.cat(e_parts, dim=1),
        torch.cat(a_parts, dim=1),
        torch.cat(s_parts, dim=1),
        prefix_cap,
    )


# -- 5 nodes --------------------------------------------------------------------


class SaccadeInput(Node):
    """Input node forwarding chunked monocular saccade observations and queries
    with their write timestamp."""

    def __init__(
        self,
        *,
        chunk_size: int,
        size: int,
        vae_grid: int,
        vae_channels: int,
        n_tokens: int,
        dtype: torch.dtype,
        period: float,
        device: Device = "cpu",
    ) -> None:
        super().__init__(device=device, period=period)
        obs = TensorSpec((chunk_size, 3, size, size), torch.uint8)
        u = TensorSpec((chunk_size, 3, size, size), dtype)
        eps = TensorSpec((chunk_size, vae_grid, vae_grid, vae_channels), dtype)
        pa_hidden = TensorSpec((chunk_size, n_tokens), torch.bool)
        a = TensorSpec((chunk_size, ACTION_DIM), dtype)
        bool_seq = TensorSpec((chunk_size,), torch.bool)
        long_seq = TensorSpec((chunk_size,), torch.long)

        self.sample_spec = DictSpec(
            SaccadeSample,
            obs=obs,
            u=u,
            eps=eps,
            pa_hidden=pa_hidden,
            a=a,
            reset=bool_seq,
            seg_id=long_seq,
            query_valid=bool_seq,
            src_offset=long_seq,
            tgt_offset=long_seq,
            delta_t=long_seq,
            target_action=a,
            mask=bool_seq,
        )
        self.act_spec = DictSpec(
            SaccadeActivity,
            obs=obs,
            u=u,
            eps=eps,
            pa_hidden=pa_hidden,
            a=a,
            reset=bool_seq,
            seg_id=long_seq,
            query_valid=bool_seq,
            src_offset=long_seq,
            tgt_offset=long_seq,
            delta_t=long_seq,
            target_action=a,
            mask=bool_seq,
            time=TimestampSpec(),
        )
        self.prev: Port[Any, SaccadeSample] = Port(recv=self.sample_spec)
        self.next: Port[SaccadeActivity, Any] = Port(send=self.act_spec)

    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        sample, written_at = self.prev.recv_with_time()
        self.next.send(
            {
                "obs": sample["obs"],
                "u": sample["u"],
                "eps": sample["eps"],
                "pa_hidden": sample["pa_hidden"],
                "a": sample["a"],
                "reset": sample["reset"],
                "seg_id": sample["seg_id"],
                "query_valid": sample["query_valid"],
                "src_offset": sample["src_offset"],
                "tgt_offset": sample["tgt_offset"],
                "delta_t": sample["delta_t"],
                "target_action": sample["target_action"],
                "mask": sample["mask"],
                "time": Timestamp(ns=0) if written_at is None else written_at,
            }
        )


class VAENode(Node):
    """Stage 1 VAE node: learns its local ``beta``-ELBO only and sends detached
    merged tokens ``y_t`` ``(L, 64, 32)`` forward on a unidirectional port."""

    def __init__(
        self,
        vae: PatchVAE,
        *,
        in_spec: DictSpec[SaccadeActivity],
        tau: pc.TimeConstants,
        optimizer: Optimizer,
        learn_interval: float | None,
        beta: float = 1.0,
        amp_bf16: bool = False,
        compile_model: bool = False,
        device: Device = "cpu",
    ) -> None:
        super().__init__(device=device, period=tau.period)
        if not (0.0 <= beta < math.inf):
            raise ValueError(f"beta must be finite and >= 0, got {beta!r}")
        self.vae = vae
        self._beta = beta
        self._amp_bf16 = amp_bf16
        self._posterior_fn: Any = (
            torch.compile(_vae_posterior) if compile_model else _vae_posterior
        )
        self._decode_fn: Any = (
            torch.compile(_vae_decode) if compile_model else _vae_decode
        )
        self.clock = pc.clock.LearnClock.of(
            tau, period=self.period, learn_interval=learn_interval
        )
        self._params = [p for p in vae.parameters() if p.requires_grad]
        self.optimizer = optimizer.bind(self._params)

        obs_spec = in_spec.field("obs", TensorSpec)
        self._b = obs_spec.shape[0]
        self._d_vals = math.prod(obs_spec.shape[1:])
        dtype = vae.log_sigma.dtype
        n_tok = PA_GRID * PA_GRID
        tok_dim = 4 * vae.channels
        tok_spec = TensorSpec((self._b, n_tok, tok_dim), dtype)

        self.tok_spec = DictSpec(
            VAETokens,
            tokens=tok_spec,
            pa_hidden=in_spec.field("pa_hidden", TensorSpec),
            a=in_spec.field("a", TensorSpec),
            reset=in_spec.field("reset", TensorSpec),
            seg_id=in_spec.field("seg_id", TensorSpec),
            query_valid=in_spec.field("query_valid", TensorSpec),
            src_offset=in_spec.field("src_offset", TensorSpec),
            tgt_offset=in_spec.field("tgt_offset", TensorSpec),
            delta_t=in_spec.field("delta_t", TensorSpec),
            target_action=in_spec.field("target_action", TensorSpec),
            mask=in_spec.field("mask", TensorSpec),
            time=TimestampSpec(),
        )
        self.prev: Port[Any, SaccadeActivity] = Port(recv=in_spec)
        # Unidirectional: zero credit enters Stage 1 from Stage 2 or Stage 3.
        self.next: Port[VAETokens, Any] = Port(send=self.tok_spec)
        self.stats = Port(send=VAE_STATS)

    def _ctx(self) -> Any:
        return _autocast_ctx(self.vae.log_sigma.device, self._amp_bf16)

    def _elbo_grad(
        self, obs: Tensor, u: Tensor, eps: Tensor, valid: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, list[Tensor]]:
        dt = self.vae.log_sigma.dtype
        u_clean = torch.where(rows(valid, u), u.to(dt), 0.0)
        eps_clean = torch.where(rows(valid, eps), eps.to(dt), 0.0)
        n, weight = _count(valid, u_clean)
        per_n = n.clamp(min=1)
        with torch.enable_grad():
            with self._ctx():
                mu_raw, logvar_raw = self._posterior_fn(self.vae, obs)
            mu, logvar = mu_raw.to(dt), logvar_raw.to(dt)
            z = mu + (0.5 * logvar).exp() * eps_clean
            with self._ctx():
                y_hat = self._decode_fn(self.vae, z).to(dt)
            y = (obs.to(dt) + u_clean) / LEVELS
            nll_b = torch.where(valid, gauss_nll(y, y_hat, self.vae.log_sigma), 0.0)
            kl_b = torch.where(valid, gauss_kl(mu, logvar).flatten(1).sum(1), 0.0)
            loss_b = (
                nll_b
                if self._beta == 0.0
                else (nll_b + kl_b if self._beta == 1.0 else nll_b + self._beta * kl_b)
            )
            elbo_b = loss_b / self._d_vals
            energy = weight * elbo_b.sum()
            g_theta = list(
                torch.autograd.grad(energy, self._params, materialize_grads=True)
            )
        sq_b = torch.where(valid, (y - y_hat.detach()).square().flatten(1).sum(1), 0.0)
        return (
            merge(mu.detach()),
            elbo_b.detach().sum() / per_n,
            nll_b.detach().sum() / per_n,
            kl_b.detach().sum() / per_n,
            sq_b.sum() / per_n,
            g_theta,
        )

    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        act = self.prev.recv()
        tick = self.clock.tick(dt, act["time"], self.timer.now())
        valid = act["mask"]
        learn = tick.learn and bool(valid.any())
        if not learn or not self._params:
            with torch.no_grad():
                with self._ctx():
                    mu = self._posterior_fn(self.vae, act["obs"])[0].to(
                        self.vae.log_sigma.dtype
                    )
                tokens = merge(mu).detach()
            self.next.send(
                {
                    "tokens": tokens,
                    "pa_hidden": act["pa_hidden"],
                    "a": act["a"],
                    "reset": act["reset"],
                    "seg_id": act["seg_id"],
                    "query_valid": act["query_valid"],
                    "src_offset": act["src_offset"],
                    "tgt_offset": act["tgt_offset"],
                    "delta_t": act["delta_t"],
                    "target_action": act["target_action"],
                    "mask": valid,
                    "time": act["time"],
                }
            )
            if learn:
                zero = torch.zeros((), dtype=torch.float32, device=self.device)
                self.stats.send(
                    {
                        "elbo": zero,
                        "nll": zero,
                        "kl": zero,
                        "sq": zero,
                        "log_sigma": self.vae.log_sigma.detach().float(),
                        "time": act["time"],
                    }
                )
            return

        tokens, elbo, nll, kl, sq, g_theta = self._elbo_grad(
            act["obs"], act["u"], act["eps"], valid
        )
        self.next.send(
            {
                "tokens": tokens,
                "pa_hidden": act["pa_hidden"],
                "a": act["a"],
                "reset": act["reset"],
                "seg_id": act["seg_id"],
                "query_valid": act["query_valid"],
                "src_offset": act["src_offset"],
                "tgt_offset": act["tgt_offset"],
                "delta_t": act["delta_t"],
                "target_action": act["target_action"],
                "mask": valid,
                "time": act["time"],
            }
        )
        self.stats.send(
            {
                "elbo": elbo.float(),
                "nll": nll.float(),
                "kl": kl.float(),
                "sq": sq.float(),
                "log_sigma": self.vae.log_sigma.detach().float(),
                "time": act["time"],
            }
        )
        self.optimizer.step_([g / self._b for g in g_theta], tick.elapsed)


class PAEncoderNode(Node):
    """Stage 2 PA encoder node: encodes masked context ``h_ctx`` for ``PAPredictorNode``,
    relaxes PC-ALM state ``(r, lam)``, and emits full-visible detached ``E_t``
    on unidirectional ``full_out`` to ``WorldModelNode`` (zero credit from Stage 3)."""

    def __init__(
        self,
        encoder: PAEncoder,
        *,
        tok_spec: DictSpec[VAETokens],
        tau: pc.TimeConstants,
        optimizer: Optimizer,
        learn_interval: float | None,
        amp_bf16: bool = False,
        compile_model: bool = False,
        device: Device = "cpu",
    ) -> None:
        super().__init__(device=device, period=tau.period)
        self.encoder = encoder
        self._amp_bf16 = amp_bf16
        self._tau = tau
        self._encode_fn: Any = (
            torch.compile(_pa_encode) if compile_model else _pa_encode
        )
        self.clock = pc.clock.LearnClock.of(
            tau, period=self.period, learn_interval=learn_interval
        )
        self._params = [p for p in encoder.parameters() if p.requires_grad]
        self.optimizer = optimizer.bind(self._params)

        y_spec = tok_spec.field("tokens", TensorSpec)
        self._b = y_spec.shape[0]
        n_tok = y_spec.shape[1]
        h_spec = TensorSpec((self._b, n_tok, encoder.width), y_spec.dtype)
        self.r = h_spec.zeros(device=self.device)
        self.lam = h_spec.zeros(device=self.device)

        self.act_spec = DictSpec(
            PAActivity,
            h=h_spec,
            y=y_spec,
            hidden=tok_spec.field("pa_hidden", TensorSpec),
            mask=tok_spec.field("mask", TensorSpec),
            time=TimestampSpec(),
        )
        self.full_spec = DictSpec(
            PAFullTokens,
            tokens=h_spec,
            a=tok_spec.field("a", TensorSpec),
            reset=tok_spec.field("reset", TensorSpec),
            seg_id=tok_spec.field("seg_id", TensorSpec),
            query_valid=tok_spec.field("query_valid", TensorSpec),
            src_offset=tok_spec.field("src_offset", TensorSpec),
            tgt_offset=tok_spec.field("tgt_offset", TensorSpec),
            delta_t=tok_spec.field("delta_t", TensorSpec),
            target_action=tok_spec.field("target_action", TensorSpec),
            mask=tok_spec.field("mask", TensorSpec),
            time=TimestampSpec(),
        )
        # Unidirectional receive from VAENode; unidirectional send to WorldModelNode.
        self.prev: Port[Any, VAETokens] = Port(recv=tok_spec)
        self.next: MultiPort[PAActivity, Tensor] = MultiPort(
            send=self.act_spec, recv=h_spec
        )
        self.full_out: Port[PAFullTokens, Any] = Port(send=self.full_spec)

    def _ctx(self) -> Any:
        return _autocast_ctx(self.r.device, self._amp_bf16)

    def _encode_visible(self, tokens: Tensor, hidden: Tensor) -> Tensor:
        dt = self.r.dtype
        with self._ctx():
            h = self._encode_fn(self.encoder, tokens, hidden)
        return torch.where(hidden[..., None], 0.0, h.to(dt))

    @torch.no_grad()
    def _encode_full(self, tokens: Tensor) -> Tensor:
        dt = self.r.dtype
        with self._ctx():
            e = self._encode_fn(self.encoder, tokens, None)
        return e.to(dt).detach()

    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        act = self.prev.recv()
        tick = self.clock.tick(dt, act["time"], self.timer.now())
        if tick.new:
            self.r.zero_()
            self.lam.zero_()
        valid = act["mask"]
        tokens = act["tokens"].detach()
        hidden = act["pa_hidden"]

        if not self._params:
            # Frozen PAEncoder assumes PAPredictorNode is also frozen
            # (freeze_vae_pa=True), so sending zero self.r preserves ports.
            _ = self.next.recv()
            e_full = self._encode_full(tokens)
            self.next.send(
                {
                    "h": self.r,
                    "y": tokens,
                    "hidden": hidden,
                    "mask": valid,
                    "time": act["time"],
                }
            )
            self.full_out.send(
                {
                    "tokens": e_full,
                    "a": act["a"],
                    "reset": act["reset"],
                    "seg_id": act["seg_id"],
                    "query_valid": act["query_valid"],
                    "src_offset": act["src_offset"],
                    "tgt_offset": act["tgt_offset"],
                    "delta_t": act["delta_t"],
                    "target_action": act["target_action"],
                    "mask": valid,
                    "time": act["time"],
                }
            )
            return

        g = sum(self.next.recv().values(), torch.zeros_like(self.r))
        pc.functional.relax_(self.r, self.lam, g, tick.dt, self._tau)

        learn = tick.learn and bool(valid.any())

        if not learn:
            with torch.no_grad():
                h_ctx = self._encode_visible(tokens, hidden)
            g_theta: list[Tensor] = []
        else:
            delta = torch.where(rows(valid, self.r), self.r + self.lam, 0.0)
            with torch.enable_grad():
                h_ctx = self._encode_visible(tokens, hidden)
                energy = (h_ctx * -delta).sum()
                g_theta = list(
                    torch.autograd.grad(energy, self._params, materialize_grads=True)
                )
            h_ctx = h_ctx.detach()

        e_full = self._encode_full(tokens)
        self.next.send(
            {
                "h": h_ctx,
                "y": tokens,
                "hidden": hidden,
                "mask": valid,
                "time": act["time"],
            }
        )
        self.full_out.send(
            {
                "tokens": e_full,
                "a": act["a"],
                "reset": act["reset"],
                "seg_id": act["seg_id"],
                "query_valid": act["query_valid"],
                "src_offset": act["src_offset"],
                "tgt_offset": act["tgt_offset"],
                "delta_t": act["delta_t"],
                "target_action": act["target_action"],
                "mask": valid,
                "time": act["time"],
            }
        )
        if learn:
            self.optimizer.step_([g / self._b for g in g_theta], tick.elapsed)


class PAPredictorNode(Node):
    """Stage 2 PA predictor output node: predicts masked PA tokens from ``h_ctx``
    and sends credit ``g_pa`` back to ``PAEncoderNode``."""

    def __init__(
        self,
        predictor: PAPredictor,
        *,
        act_spec: DictSpec[PAActivity],
        tau: pc.TimeConstants,
        optimizer: Optimizer,
        learn_interval: float | None,
        amp_bf16: bool = False,
        compile_model: bool = False,
        device: Device = "cpu",
    ) -> None:
        super().__init__(device=device, period=tau.period)
        self.predictor = predictor
        self._amp_bf16 = amp_bf16
        self._pred_fn: Any = (
            torch.compile(_pa_predict) if compile_model else _pa_predict
        )
        self.clock = pc.clock.LearnClock.of(
            tau, period=self.period, learn_interval=learn_interval
        )
        self._params = [p for p in predictor.parameters() if p.requires_grad]
        self.optimizer = optimizer.bind(self._params)

        h_spec = act_spec.field("h", TensorSpec)
        self._b = h_spec.shape[0]
        self.prev: Port[Tensor, PAActivity] = Port(send=h_spec, recv=act_spec)
        self.stats = Port(send=PA_STATS)

    def _ctx(self, dev: torch.device) -> Any:
        return _autocast_ctx(dev, self._amp_bf16)

    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        act = self.prev.recv()
        tick = self.clock.tick(dt, act["time"], self.timer.now())
        if not self._params:
            self.prev.send(torch.zeros_like(act["h"]))
            self.stats.send(
                {
                    "loss": torch.zeros((), dtype=torch.float32, device=self.device),
                    "time": act["time"],
                }
            )
            return
        valid = act["mask"]
        learn = tick.learn and bool(valid.any())
        n, weight = _count(valid, act["h"])
        params = self._params if learn else []
        hidden = act["hidden"]

        with torch.enable_grad():
            leaf = act["h"].detach().requires_grad_()
            scored = rows(valid, act["y"]) & hidden[..., None]
            target = torch.where(scored, act["y"].detach(), 0.0)
            with self._ctx(leaf.device):
                y_hat = self._pred_fn(self.predictor, leaf, hidden).to(leaf.dtype)
            sq = (y_hat - target).square().mean(-1)
            err = torch.where(hidden, sq, 0.0)
            per = err.sum(1) / hidden.sum(1).clamp(min=1)
            per_valid = torch.where(valid, per, 0.0)
            energy = weight * per_valid.sum()
            loss_stat = per_valid.detach().sum() / n.clamp(min=1)
            g_in, *g_theta = torch.autograd.grad(
                energy, [leaf, *params], materialize_grads=True
            )
        self.prev.send(g_in)
        self.stats.send({"loss": loss_stat.float(), "time": act["time"]})
        if learn:
            self.optimizer.step_([g / self._b for g in g_theta], tick.elapsed)


class WorldModelNode(Node):
    """Stage 3 world model node: owns ``StatefulMinGRUStack``, ``SpatialSlotMinGRU``,
    or ``CausalWindowViT``, maintains persistent recurrent state ``_b_state``
    (reset only on ``act['reset']``) and causal history ring ``(b, a, E, seg)``,
    and guards wait-steps via ``_committed_time_ns`` so post-commit states are
    never re-evaluated on old inputs."""

    def __init__(
        self,
        world_model: WorldModel,
        *,
        in_spec: DictSpec[Any],
        tau: pc.TimeConstants,
        optimizer: Optimizer,
        learn_interval: float | None,
        s_max: int = S_MAX,
        use_trace: bool = False,
        amp_bf16: bool = False,
        compile_model: bool = False,
        device: Device = "cpu",
    ) -> None:
        super().__init__(device=device, period=tau.period)
        self.world_model = world_model
        self._tau = tau
        self._amp_bf16 = amp_bf16
        self._compile_model = compile_model
        self._is_mingru = isinstance(
            world_model, (StatefulMinGRUStack, SpatialSlotMinGRU)
        )
        self._use_trace = use_trace

        tok_spec = in_spec.field("tokens", TensorSpec)
        self._l = tok_spec.shape[0]
        n_tok = tok_spec.shape[1]
        d_in_pa = tok_spec.shape[2]
        in_dtype = tok_spec.dtype
        if use_trace and (
            not isinstance(world_model, StatefulMinGRUStack) or self._l != 1
        ):
            raise ValueError(
                "use_trace requires StatefulMinGRUStack and chunk_size == 1"
            )
        if use_trace and compile_model:
            raise ValueError("use_trace and compile_model cannot be combined")

        if self._is_mingru:
            assert isinstance(world_model, (StatefulMinGRUStack, SpatialSlotMinGRU))
            d_belief = world_model.d_model
            window = 1
            self._wm_fn: Any = (
                torch.compile(_wm_mingru_scan) if compile_model else _wm_mingru_scan
            )
            self.b_state = _StateTuple(
                world_model.init_state(1, device=self.device, dtype=in_dtype)
            )
            self.traces = _TraceList(
                world_model.make_traces((1,))
                if (use_trace and isinstance(world_model, StatefulMinGRUStack))
                else ()
            )
        else:
            assert isinstance(world_model, CausalWindowViT)
            d_belief = world_model.d_out
            window = world_model.window
            self._wm_fn = (
                torch.compile(_wm_window_vit) if compile_model else _wm_window_vit
            )
            self.b_state = _StateTuple(())
            self.traces = _TraceList(())

        self._window = window
        ring_cap = max(s_max + 1, window)
        self.ring = _HistoryRing(
            ring_cap,
            d_belief=d_belief,
            n_tok=n_tok,
            d_in_pa=d_in_pa,
            dtype=in_dtype,
            device=self.device,
        )

        self.clock = pc.clock.LearnClock.of(
            tau, period=self.period, learn_interval=learn_interval
        )
        self._params = [p for p in world_model.parameters() if p.requires_grad]
        self.optimizer = optimizer.bind(self._params)

        b_spec = TensorSpec((1, self._l, d_belief), in_dtype)
        self.r = b_spec.zeros(device=self.device)
        self.lam = b_spec.zeros(device=self.device)
        self._committed_time_ns: int | None = None
        self.register_state("_committed_time_ns")

        self.act_spec = DictSpec(
            WMActivity,
            b_seq=b_spec,
            b_hist=TensorSpec((self._l, d_belief), in_dtype),
            src_idx=TensorSpec((self._l,), torch.long),
            e_tgt=tok_spec,
            a_q=in_spec.field("target_action", TensorSpec),
            delta_t=in_spec.field("delta_t", TensorSpec),
            query_valid=in_spec.field("query_valid", TensorSpec),
            time=TimestampSpec(),
        )
        self.prev: Port[Any, Any] = Port(recv=in_spec)
        self.next: MultiPort[WMActivity, Tensor] = MultiPort(
            send=self.act_spec, recv=b_spec
        )

    def _ctx(self) -> Any:
        return _autocast_ctx(self.r.device, self._amp_bf16)

    def _scan_ctx(self) -> Any:
        return nullcontext() if self._compile_model else triton_scan(False)

    def _eval_backbone(
        self,
        e_chunk: Tensor,
        a_chunk: Tensor,
        reset: Tensor,
        seg_id: Tensor,
    ) -> tuple[Tensor, tuple[Tensor, ...] | None]:
        dt = self.r.dtype
        if self._is_mingru:
            with self._scan_ctx(), self._ctx():
                b_seq, next_state = self._wm_fn(
                    self.world_model,
                    e_chunk[None],
                    a_chunk[None],
                    self.b_state.tensors,
                    reset[None],
                )
            return b_seq.to(dt), next_state
        e_full, a_full, seg_full, prefix_len = _assemble_window_vit_inputs(
            self.ring, e_chunk, a_chunk, seg_id, self._window
        )
        with self._ctx():
            b_seq = self._wm_fn(self.world_model, e_full, a_full, seg_full, prefix_len)
        return b_seq.to(dt), None

    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        act = self.prev.recv()
        tick = self.clock.tick(dt, act["time"], self.timer.now())
        time_ns = act["time"].ns
        # Pipeline wait-step guard: do not re-run scan / WindowViT with post-commit
        # state or shifted rings while prev still holds pre-arrival or committed data.
        if time_ns == 0 or time_ns == self._committed_time_ns:
            return

        if tick.new:
            self.r.zero_()
            self.lam.zero_()
        g = sum(self.next.recv().values(), torch.zeros_like(self.r))
        pc.functional.relax_(self.r, self.lam, g, tick.dt, self._tau)

        e_chunk = act["tokens"].detach()
        a_chunk = act["a"]
        reset = act["reset"]
        seg_id = act["seg_id"]
        valid_mask = act["mask"]
        eff_query_valid = act["query_valid"] & valid_mask
        has_valid_queries = bool(eff_query_valid.any())
        has_valid_steps = bool(valid_mask.any())

        b_hist, src_idx, e_tgt = _resolve_queries(
            self.ring, e_chunk, act["src_offset"], act["tgt_offset"], eff_query_valid
        )

        g_theta: list[Tensor] = []
        next_b_state: tuple[Tensor, ...] | None = None
        if not tick.learn:
            with torch.no_grad():
                b_seq, _ = self._eval_backbone(e_chunk, a_chunk, reset, seg_id)
        elif self._use_trace:
            assert isinstance(self.world_model, StatefulMinGRUStack)
            delta = self.r + self.lam
            with torch.no_grad():
                b_t, next_b_state, states_in = self.world_model.advance_traces(
                    e_chunk,
                    a_chunk,
                    self.b_state.tensors,
                    self.traces.traces,
                    reset=reset,
                )
            b_seq = b_t[None]
            if has_valid_queries:
                g_theta = self.world_model.trace_grads(
                    e_chunk,
                    a_chunk,
                    states_in,
                    self.traces.traces,
                    delta_top=-delta[:, 0],
                )
        else:
            if has_valid_queries:
                delta = self.r + self.lam
                with torch.enable_grad():
                    b_seq, next_b_state = self._eval_backbone(
                        e_chunk, a_chunk, reset, seg_id
                    )
                    energy = (b_seq * -delta).sum()
                    g_theta = list(
                        torch.autograd.grad(
                            energy, self._params, materialize_grads=True
                        )
                    )
                b_seq = b_seq.detach()
                if next_b_state is not None:
                    next_b_state = tuple(s.detach() for s in next_b_state)
            else:
                with torch.no_grad():
                    b_seq, next_b_state = self._eval_backbone(
                        e_chunk, a_chunk, reset, seg_id
                    )

        self.next.send(
            {
                "b_seq": b_seq.detach(),
                "b_hist": b_hist,
                "src_idx": src_idx,
                "e_tgt": e_tgt,
                "a_q": act["target_action"],
                "delta_t": act["delta_t"],
                "query_valid": eff_query_valid,
                "time": act["time"],
            }
        )

        if tick.learn:
            if has_valid_steps:
                if next_b_state is not None:
                    self.b_state.set_(next_b_state)
                self.ring.append_(b_seq[0].detach(), a_chunk, e_chunk, seg_id)
            self._committed_time_ns = time_ns
            if has_valid_queries:
                # Trajectory-level Stage 3 gradient: divide by 1 (NOT L).
                self.optimizer.step_(g_theta, tick.elapsed)


class ActionPredictorNode(Node):
    """Stage 3 ActionPredictor output node: predicts target PA tokens from
    belief, query action, and signed lag, sending credit ``g_wm`` back to
    ``WorldModelNode``."""

    def __init__(
        self,
        predictor: ActionPredictor,
        *,
        act_spec: DictSpec[WMActivity],
        tau: pc.TimeConstants,
        optimizer: Optimizer,
        learn_interval: float | None,
        amp_bf16: bool = False,
        compile_model: bool = False,
        device: Device = "cpu",
    ) -> None:
        super().__init__(device=device, period=tau.period)
        self.predictor = predictor
        self._amp_bf16 = amp_bf16
        self._pred_fn: Any = (
            torch.compile(_act_predict) if compile_model else _act_predict
        )
        self.clock = pc.clock.LearnClock.of(
            tau, period=self.period, learn_interval=learn_interval
        )
        self._params = [p for p in predictor.parameters() if p.requires_grad]
        self.optimizer = optimizer.bind(self._params)

        b_spec = act_spec.field("b_seq", TensorSpec)
        self.prev: Port[Tensor, WMActivity] = Port(send=b_spec, recv=act_spec)
        self.stats = Port(send=WM_STATS)

    def _ctx(self, dev: torch.device) -> Any:
        return _autocast_ctx(dev, self._amp_bf16)

    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        act = self.prev.recv()
        tick = self.clock.tick(dt, act["time"], self.timer.now())
        valid = act["query_valid"]
        n_valid = int(valid.sum())

        if n_valid == 0:
            self.prev.send(torch.zeros_like(act["b_seq"]))
            self.stats.send(
                {
                    "loss": torch.zeros((), dtype=torch.float32, device=self.device),
                    "n_valid": torch.zeros((), dtype=torch.int64, device=self.device),
                    "time": act["time"],
                }
            )
            return

        learn = tick.learn
        params = self._params if learn else []
        with torch.enable_grad():
            leaf = act["b_seq"].detach().requires_grad_()
            use_live = valid & (act["src_idx"] >= 0)
            gathered = leaf[0, act["src_idx"].clamp(min=0)]
            b_q = torch.where(use_live[:, None], gathered, act["b_hist"].detach())
            a_q = torch.where(valid[:, None], act["a_q"], 0.0)
            delta_t = torch.where(valid, act["delta_t"], 0)
            e_tgt = torch.where(valid[:, None, None], act["e_tgt"].detach(), 0.0)
            with self._ctx(leaf.device):
                pred = self._pred_fn(self.predictor, b_q, a_q, delta_t).to(leaf.dtype)
            energy = wm_loss(pred, e_tgt, valid)
            g_wm, *g_theta = torch.autograd.grad(
                energy, [leaf, *params], materialize_grads=True
            )

        self.prev.send(g_wm)
        self.stats.send(
            {
                "loss": energy.detach().float(),
                "n_valid": torch.tensor(n_valid, dtype=torch.int64, device=self.device),
                "time": act["time"],
            }
        )
        if learn:
            # Trajectory-level Stage 3 gradient: divide by 1 (NOT L).
            self.optimizer.step_(list(g_theta), tick.elapsed)


# -- 5-node network -------------------------------------------------------------


class SaccadePC(mujou.Network):
    """3-stage, 5-node local asynchronous ``PC-ALM`` network for ``exp/saccade``."""

    def __init__(
        self,
        vae: PatchVAE,
        pa_encoder: PAEncoder | None,
        pa_predictor: PAPredictor | None,
        world_model: WorldModel,
        action_predictor: ActionPredictor,
        *,
        chunk_size: int,
        tau: pc.TimeConstants,
        optimizers: Mapping[str, Optimizer],
        learn_interval: float | None,
        size: int = 128,
        s_max: int = S_MAX,
        beta: float = 1.0,
        use_trace: bool = False,
        precision: str = "fp32",
        compile_model: bool = False,
        device: Device = "cpu",
    ) -> None:
        super().__init__()
        if (pa_encoder is None) != (pa_predictor is None):
            raise ValueError(
                "pa_encoder and pa_predictor must both be provided or both None"
            )
        if precision not in PRECISIONS:
            raise ValueError(
                f"precision must be one of {PRECISIONS}, not {precision!r}"
            )
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if compile_model:
            _prepare_compile_runtime(torch.device(device))

        self._device_obj = torch.device(device)
        self.tau = tau
        self.has_pa = pa_encoder is not None
        amp_bf16 = precision == "bf16"
        dtype = vae.log_sigma.dtype
        vae_grid = size // vae.patch

        self.inp = SaccadeInput(
            chunk_size=chunk_size,
            size=size,
            vae_grid=vae_grid,
            vae_channels=vae.channels,
            n_tokens=PA_GRID * PA_GRID,
            dtype=dtype,
            period=tau.period,
            device=device,
        )
        self.vae = VAENode(
            vae,
            in_spec=self.inp.act_spec,
            tau=tau,
            optimizer=optimizers["vae"],
            learn_interval=learn_interval,
            beta=beta,
            amp_bf16=amp_bf16,
            compile_model=compile_model,
            device=device,
        )

        self.pa_enc: PAEncoderNode | None
        self.pa_pred: PAPredictorNode | None
        if pa_encoder is not None and pa_predictor is not None:
            self.pa_enc = PAEncoderNode(
                pa_encoder,
                tok_spec=self.vae.tok_spec,
                tau=tau,
                optimizer=optimizers["pa_enc"],
                learn_interval=learn_interval,
                amp_bf16=amp_bf16,
                compile_model=compile_model,
                device=device,
            )
            self.pa_pred = PAPredictorNode(
                pa_predictor,
                act_spec=self.pa_enc.act_spec,
                tau=tau,
                optimizer=optimizers["pa_pred"],
                learn_interval=learn_interval,
                amp_bf16=amp_bf16,
                compile_model=compile_model,
                device=device,
            )
            wm_in_spec: DictSpec[Any] = self.pa_enc.full_spec
        else:
            self.pa_enc = None
            self.pa_pred = None
            wm_in_spec = self.vae.tok_spec

        self.wm = WorldModelNode(
            world_model,
            in_spec=wm_in_spec,
            tau=tau,
            optimizer=optimizers["wm"],
            learn_interval=learn_interval,
            s_max=s_max,
            use_trace=use_trace,
            amp_bf16=amp_bf16,
            compile_model=compile_model,
            device=device,
        )
        self.act_pred = ActionPredictorNode(
            action_predictor,
            act_spec=self.wm.act_spec,
            tau=tau,
            optimizer=optimizers["act_pred"],
            learn_interval=learn_interval,
            amp_bf16=amp_bf16,
            compile_model=compile_model,
            device=device,
        )

        self.inp.next.connect(self.vae.prev)
        if self.pa_enc is not None and self.pa_pred is not None:
            self.vae.next.connect(self.pa_enc.prev)
            self.pa_enc.next.connect(self.pa_pred.prev)
            self.pa_enc.full_out.connect(self.wm.prev)
            self.pa_stats: Port[PAStats, Any] | None = self.pa_pred.stats
        else:
            self.vae.next.connect(self.wm.prev)
            self.pa_stats = None
        self.wm.next.connect(self.act_pred.prev)

        self.prev = self.inp.prev
        self.vae_stats = self.vae.stats
        self.wm_stats = self.act_pred.stats

        if compile_model:
            self._warmup_compile()

    def warmup(self, run: mujou.ManualRun) -> None:
        """Advance ``STEPS_PER_BATCH`` empty steps so every node's ``LearnClock``
        completes its initial ``time=0`` interval before the first ``run.write``.
        """
        for _ in range(STEPS_PER_BATCH):
            run.step(self.tau.period)

    def _warmup_compile(self) -> None:
        """Warm up all per-node compiled graphs sequentially on the main thread
        before ``mujou`` spawns worker threads."""
        dev = self._device_obj
        dt = self.vae.vae.log_sigma.dtype
        obs_dummy = self.inp.act_spec.field("obs", TensorSpec).zeros(device=dev)
        hid_dummy = self.inp.act_spec.field("pa_hidden", TensorSpec).zeros(device=dev)
        hid_dummy[:, ::2] = True
        a_dummy = self.inp.act_spec.field("a", TensorSpec).zeros(device=dev)
        reset_dummy = self.inp.act_spec.field("reset", TensorSpec).zeros(device=dev)
        seg_dummy = self.inp.act_spec.field("seg_id", TensorSpec).zeros(device=dev)
        dt_dummy = self.inp.act_spec.field("delta_t", TensorSpec).zeros(device=dev)

        # 1. VAENode inference & autograd paths.
        with torch.no_grad(), self.vae._ctx():
            _ = self.vae._posterior_fn(self.vae.vae, obs_dummy)
        if self.vae._params:
            with torch.enable_grad():
                with self.vae._ctx():
                    mu_r, lv_r = self.vae._posterior_fn(self.vae.vae, obs_dummy)
                z = mu_r.to(dt) + lv_r.to(dt) * 0.0
                with self.vae._ctx():
                    y_r = self.vae._decode_fn(self.vae.vae, z).to(dt)
                torch.autograd.grad(y_r.sum(), self.vae._params, allow_unused=True)

        # 2. PAEncoderNode & PAPredictorNode paths.
        if self.pa_enc is not None and self.pa_pred is not None:
            y_tok_dummy = self.vae.tok_spec.field("tokens", TensorSpec).zeros(
                device=dev
            )
            with torch.no_grad():
                if self.pa_enc._params:
                    _ = self.pa_enc._encode_visible(y_tok_dummy, hid_dummy)
                _ = self.pa_enc._encode_full(y_tok_dummy)
            if self.pa_enc._params:
                with torch.enable_grad():
                    h_enc = self.pa_enc._encode_visible(y_tok_dummy, hid_dummy)
                    torch.autograd.grad(
                        h_enc.sum(), self.pa_enc._params, allow_unused=True
                    )

            if self.pa_pred._params:
                h_dummy = (
                    self.pa_enc.act_spec.field("h", TensorSpec)
                    .zeros(device=dev)
                    .requires_grad_()
                )
                with torch.enable_grad():
                    with self.pa_pred._ctx(dev):
                        y_hat = self.pa_pred._pred_fn(
                            self.pa_pred.predictor, h_dummy, hid_dummy
                        ).to(dt)
                    torch.autograd.grad(
                        y_hat.sum(),
                        [h_dummy, *self.pa_pred._params],
                        allow_unused=True,
                    )

        # 3. WorldModelNode & ActionPredictorNode paths.
        wm_in_spec = (
            self.pa_enc.full_spec if self.pa_enc is not None else self.vae.tok_spec
        )
        e_dummy = wm_in_spec.field("tokens", TensorSpec).zeros(device=dev)
        with torch.no_grad():
            _ = self.wm._eval_backbone(e_dummy, a_dummy, reset_dummy, seg_dummy)
        with torch.enable_grad():
            b_wm, _ = self.wm._eval_backbone(e_dummy, a_dummy, reset_dummy, seg_dummy)
            torch.autograd.grad(b_wm.sum(), self.wm._params, allow_unused=True)

        b_q_dummy = (
            self.wm.act_spec.field("b_hist", TensorSpec)
            .zeros(device=dev)
            .requires_grad_()
        )
        with torch.enable_grad():
            with self.act_pred._ctx(dev):
                e_hat = self.act_pred._pred_fn(
                    self.act_pred.predictor, b_q_dummy, a_dummy, dt_dummy
                ).to(dt)
            torch.autograd.grad(
                e_hat.sum(),
                [b_q_dummy, *self.act_pred._params],
                allow_unused=True,
            )

        if dev.type == "cuda":
            torch.cuda.empty_cache()


# -- exact BP step reference & runner helper ------------------------------------


@dataclass
class BPState:
    """Persistent recurrent & FIFO ring state for ``bp_chunk_step``."""

    b_state: _StateTuple
    ring: _HistoryRing
    traces: _TraceList
    batch_size: int = 1

    @classmethod
    def init(
        cls,
        world_model: WorldModel,
        *,
        s_max: int = S_MAX,
        d_in_pa: int | None = None,
        n_tok: int = PA_GRID * PA_GRID,
        use_trace: bool = False,
        batch_size: int = 1,
        dtype: torch.dtype | None = None,
        device: Device = "cpu",
    ) -> BPState:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if use_trace and batch_size != 1:
            raise ValueError(f"use_trace requires batch_size == 1, got {batch_size}")
        dev = torch.device(device)
        if isinstance(world_model, (StatefulMinGRUStack, SpatialSlotMinGRU)):
            dt = world_model.first.gate.weight.dtype if dtype is None else dtype
            d_belief = world_model.d_model
            in_pa = world_model.d_in_pa if d_in_pa is None else d_in_pa
            window = 1
            if use_trace and not isinstance(world_model, StatefulMinGRUStack):
                raise ValueError("use_trace requires StatefulMinGRUStack")
            b_state = _StateTuple(
                world_model.init_state(batch_size, device=dev, dtype=dt)
            )
            traces = _TraceList(
                world_model.make_traces((1,))
                if (use_trace and isinstance(world_model, StatefulMinGRUStack))
                else ()
            )
        else:
            dt = world_model.in_proj.weight.dtype if dtype is None else dtype
            d_belief = world_model.d_out
            in_pa = world_model.d_in_pa if d_in_pa is None else d_in_pa
            window = world_model.window
            if use_trace:
                raise ValueError("use_trace requires StatefulMinGRUStack")
            b_state = _StateTuple(())
            traces = _TraceList(())

        ring = _HistoryRing(
            max(s_max + 1, window),
            d_belief=d_belief,
            n_tok=n_tok,
            d_in_pa=in_pa,
            dtype=dt,
            device=dev,
            batch_size=batch_size,
        )
        return cls(b_state=b_state, ring=ring, traces=traces, batch_size=batch_size)

    def state_dict(self) -> dict[str, Any]:
        return {
            "b_state": self.b_state.state_dict(),
            "ring": self.ring.state_dict(),
            "traces": self.traces.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any], /) -> None:
        self.b_state.load_state_dict(state["b_state"])
        self.ring.load_state_dict(state["ring"])
        self.traces.load_state_dict(state["traces"])


def _bp_chunk_step_batched(
    *,
    vae: PatchVAE,
    pa_encoder: PAEncoder | None,
    pa_predictor: PAPredictor | None,
    world_model: WorldModel,
    action_predictor: ActionPredictor,
    state: BPState,
    optimizers: Mapping[str, BoundOptimizer],
    sample: Mapping[str, Tensor],
    dt_step: float,
    beta: float,
    precision: str,
    glimpse_micro_batch: int,
) -> dict[str, Tensor]:
    if len(state.traces.traces) > 0:
        raise ValueError("use_trace is not supported for 5-D batched samples")
    b_img, length = sample["obs"].shape[:2]
    if b_img != state.batch_size:
        raise ValueError(
            f"sample batch_size {b_img} does not match state.batch_size {state.batch_size}"
        )

    amp_bf16 = precision == "bf16"
    dt = vae.log_sigma.dtype
    dev = vae.log_sigma.device
    n_total = b_img * length
    d_vals = math.prod(sample["obs"].shape[2:])

    valid = sample["mask"]
    valid_flat = valid.reshape(n_total)
    obs_flat = sample["obs"].reshape(n_total, *sample["obs"].shape[2:])
    has_valid_steps = bool(valid_flat.any())

    # 1. Stage 1 VAE (micro-batched across N = B_img * L).
    vae_params = [p for p in vae.parameters() if p.requires_grad]
    vae_frozen = len(vae_params) == 0
    y_tok_chunks: list[Tensor] = []
    if not vae_frozen and has_valid_steps:
        u_flat = sample["u"].reshape(n_total, *sample["u"].shape[2:])
        eps_flat = sample["eps"].reshape(n_total, *sample["eps"].shape[2:])
        n_valid_steps = valid_flat.to(dt).sum().clamp(min=1)
        weight_vae = n_total / n_valid_steps
        g_vae_sum: list[Tensor] | None = None
        elbo_sum = torch.zeros((), dtype=dt, device=dev)
        nll_sum = torch.zeros((), dtype=dt, device=dev)
        kl_sum = torch.zeros((), dtype=dt, device=dev)
        sq_sum = torch.zeros((), dtype=dt, device=dev)

        for start in range(0, n_total, glimpse_micro_batch):
            end = min(start + glimpse_micro_batch, n_total)
            obs_mb = obs_flat[start:end]
            valid_mb = valid_flat[start:end]
            if not bool(valid_mb.any()):
                with torch.no_grad(), _autocast_ctx(dev, amp_bf16):
                    mu_raw = vae.posterior(obs_mb)[0]
                y_tok_chunks.append(merge(mu_raw.to(dt)).detach())
                continue

            u_mb = u_flat[start:end]
            eps_mb = eps_flat[start:end]
            u_clean = torch.where(rows(valid_mb, u_mb), u_mb.to(dt), 0.0)
            eps_clean = torch.where(rows(valid_mb, eps_mb), eps_mb.to(dt), 0.0)
            with _autocast_ctx(dev, amp_bf16):
                mu_raw, lv_raw = vae.posterior(obs_mb)
            mu, logvar = mu_raw.to(dt), lv_raw.to(dt)
            z = mu + (0.5 * logvar).exp() * eps_clean
            with _autocast_ctx(dev, amp_bf16):
                y_hat = vae.decode(z).to(dt)
            y_pix = (obs_mb.to(dt) + u_clean) / LEVELS
            nll_b = torch.where(valid_mb, gauss_nll(y_pix, y_hat, vae.log_sigma), 0.0)
            kl_b = torch.where(valid_mb, gauss_kl(mu, logvar).flatten(1).sum(1), 0.0)
            loss_b = (
                nll_b
                if beta == 0.0
                else (nll_b + kl_b if beta == 1.0 else nll_b + beta * kl_b)
            )
            elbo_b = loss_b / d_vals
            energy_mb = weight_vae * elbo_b.sum()
            g_mb = torch.autograd.grad(energy_mb, vae_params, materialize_grads=True)
            if g_vae_sum is None:
                g_vae_sum = list(g_mb)
            else:
                for acc, g in zip(g_vae_sum, g_mb, strict=True):
                    acc.add_(g)
            elbo_sum = elbo_sum + elbo_b.detach().sum()
            nll_sum = nll_sum + nll_b.detach().sum()
            kl_sum = kl_sum + kl_b.detach().sum()
            sq_sum = (
                sq_sum
                + torch.where(
                    valid_mb, (y_pix - y_hat.detach()).square().flatten(1).sum(1), 0.0
                ).sum()
            )
            y_tok_chunks.append(merge(mu.detach()))

        assert g_vae_sum is not None
        g_vae = [g / n_total for g in g_vae_sum]
        elbo_stat = elbo_sum / n_valid_steps
        nll_stat = nll_sum / n_valid_steps
        kl_stat = kl_sum / n_valid_steps
        sq_stat = sq_sum / n_valid_steps
        y_tok = torch.cat(y_tok_chunks, dim=0)
    else:
        g_vae = []
        elbo_stat = torch.zeros((), dtype=dt, device=dev)
        nll_stat = torch.zeros((), dtype=dt, device=dev)
        kl_stat = torch.zeros((), dtype=dt, device=dev)
        sq_stat = torch.zeros((), dtype=dt, device=dev)
        with torch.no_grad(), _autocast_ctx(dev, amp_bf16):
            for start in range(0, n_total, glimpse_micro_batch):
                obs_mb = obs_flat[start : start + glimpse_micro_batch]
                y_tok_chunks.append(merge(vae.posterior(obs_mb)[0].to(dt)).detach())
        y_tok = torch.cat(y_tok_chunks, dim=0)

    # 2. Stage 2 PA (micro-batched across N = B_img * L).
    g_pa_enc: list[Tensor] = []
    g_pa_pred: list[Tensor] = []
    pa_frozen = (
        pa_encoder is not None
        and not any(p.requires_grad for p in pa_encoder.parameters())
        and (
            pa_predictor is None
            or not any(p.requires_grad for p in pa_predictor.parameters())
        )
    )
    if pa_encoder is not None and pa_predictor is not None:
        pa_enc_params = [p for p in pa_encoder.parameters() if p.requires_grad]
        pa_pred_params = [p for p in pa_predictor.parameters() if p.requires_grad]
        if not pa_frozen and has_valid_steps:
            pa_hidden_flat = sample["pa_hidden"].reshape(
                n_total, *sample["pa_hidden"].shape[2:]
            )
            n_pa = valid_flat.to(dt).sum().clamp(min=1)
            weight_pa = n_total / n_pa
            pa_grads_sum: list[Tensor] | None = None
            pa_loss_sum = torch.zeros((), dtype=dt, device=dev)
            for start in range(0, n_total, glimpse_micro_batch):
                end = min(start + glimpse_micro_batch, n_total)
                valid_mb = valid_flat[start:end]
                if not bool(valid_mb.any()):
                    continue
                y_mb = y_tok[start:end]
                hidden_mb = pa_hidden_flat[start:end]
                with _autocast_ctx(dev, amp_bf16):
                    h_enc = pa_encoder(y_mb, hidden_mb).to(dt)
                    h_ctx = torch.where(hidden_mb[..., None], 0.0, h_enc)
                    y_pred = pa_predictor(h_ctx, hidden_mb).to(dt)
                scored = rows(valid_mb, y_mb) & hidden_mb[..., None]
                tgt_pa = torch.where(scored, y_mb, 0.0)
                sq_pa = (y_pred - tgt_pa).square().mean(-1)
                per_pa = torch.where(hidden_mb, sq_pa, 0.0).sum(1) / hidden_mb.sum(
                    1
                ).clamp(min=1)
                per_pa_valid = torch.where(valid_mb, per_pa, 0.0)
                energy_pa_mb = weight_pa * per_pa_valid.sum()
                pa_grads_mb = torch.autograd.grad(
                    energy_pa_mb,
                    [*pa_enc_params, *pa_pred_params],
                    materialize_grads=True,
                )
                if pa_grads_sum is None:
                    pa_grads_sum = list(pa_grads_mb)
                else:
                    for acc, g in zip(pa_grads_sum, pa_grads_mb, strict=True):
                        acc.add_(g)
                pa_loss_sum = pa_loss_sum + per_pa_valid.detach().sum()

            assert pa_grads_sum is not None
            n_enc_p = len(pa_enc_params)
            g_pa_enc = [g / n_total for g in pa_grads_sum[:n_enc_p]]
            g_pa_pred = [g / n_total for g in pa_grads_sum[n_enc_p:]]
            pa_loss_stat = pa_loss_sum / n_pa
        else:
            pa_loss_stat = torch.zeros((), dtype=dt, device=dev)

        e_chunks: list[Tensor] = []
        for start in range(0, n_total, glimpse_micro_batch):
            y_mb = y_tok[start : start + glimpse_micro_batch]
            e_chunks.append(encode_full(pa_encoder, y_mb, precision=precision))
        e_flat = torch.cat(e_chunks, dim=0)
        e_seq = e_flat.reshape(b_img, length, *e_flat.shape[1:])
    else:
        pa_loss_stat = torch.zeros((), dtype=dt, device=dev)
        e_seq = y_tok.reshape(b_img, length, *y_tok.shape[1:])

    # 3. Stage 3 WorldModel + ActionPredictor over (B_img, L, ...).
    eff_query_valid = sample["query_valid"] & valid
    n_valid = int(eff_query_valid.sum())
    has_valid_queries = n_valid > 0

    b_hist, src_idx, e_tgt = _resolve_queries_batched(
        state.ring, e_seq, sample["src_offset"], sample["tgt_offset"], eff_query_valid
    )

    wm_params = [p for p in world_model.parameters() if p.requires_grad]
    act_params = [p for p in action_predictor.parameters() if p.requires_grad]
    g_wm: list[Tensor] = []
    g_act: list[Tensor] = []
    next_b_state: tuple[Tensor, ...] | None = None

    if isinstance(world_model, (StatefulMinGRUStack, SpatialSlotMinGRU)):
        with _autocast_ctx(dev, amp_bf16):
            b_seq_raw, next_b_state = world_model(
                e_seq,
                sample["a"],
                state.b_state.tensors,
                sample["reset"],
            )
        b_seq = b_seq_raw.to(dt)
    else:
        if (
            length == world_model.window
            and bool(sample["reset"][:, 0].all())
            and not bool(sample["reset"][:, 1:].any())
        ):
            with _autocast_ctx(dev, amp_bf16):
                b_seq = world_model(
                    e_seq,
                    sample["a"],
                    resets=sample["reset"],
                ).to(dt)
        else:
            e_full, a_full, seg_full, prefix_len = _assemble_window_vit_inputs_batched(
                state.ring, e_seq, sample["a"], sample["seg_id"], world_model.window
            )
            with _autocast_ctx(dev, amp_bf16):
                b_seq = world_model.forward_windows(
                    e_full, a_full, prefix_len=prefix_len, segment_ids=seg_full
                ).to(dt)

    if has_valid_queries:
        use_live = eff_query_valid & (src_idx >= 0)
        b_idx = torch.arange(b_img, device=dev, dtype=torch.long)[:, None]
        b_live = b_seq[b_idx, src_idx.clamp(min=0)]
        b_q = torch.where(use_live[:, :, None], b_live, b_hist)
        a_q = torch.where(eff_query_valid[:, :, None], sample["target_action"], 0.0)
        delta_t = torch.where(eff_query_valid, sample["delta_t"], 0)
        with _autocast_ctx(dev, amp_bf16):
            pred = action_predictor(
                b_q.reshape(n_total, -1),
                a_q.reshape(n_total, ACTION_DIM),
                delta_t.reshape(n_total),
            ).to(dt)
        loss_wm = wm_loss(
            pred,
            e_tgt.reshape(n_total, *e_tgt.shape[2:]),
            eff_query_valid.reshape(n_total),
        )
        wm_and_act = torch.autograd.grad(
            loss_wm, [*wm_params, *act_params], materialize_grads=True
        )
        n_wm_p = len(wm_params)
        g_wm = list(wm_and_act[:n_wm_p])
        g_act = list(wm_and_act[n_wm_p:])
    else:
        loss_wm = torch.zeros((), dtype=dt, device=dev)

    # 4. Commit persistent states & step optimizers simultaneously from pre-update grads.
    if has_valid_steps:
        if next_b_state is not None:
            state.b_state.set_(tuple(s.detach() for s in next_b_state))
        state.ring.append_(b_seq.detach(), sample["a"], e_seq, sample["seg_id"])

        if not vae_frozen:
            optimizers["vae"].step_(g_vae, dt_step)
        if pa_encoder is not None and pa_predictor is not None and not pa_frozen:
            optimizers["pa_enc"].step_(g_pa_enc, dt_step)
            optimizers["pa_pred"].step_(g_pa_pred, dt_step)
    if has_valid_queries:
        optimizers["wm"].step_(g_wm, dt_step)
        optimizers["act_pred"].step_(g_act, dt_step)

    return {
        "elbo": elbo_stat.detach(),
        "nll": nll_stat.detach(),
        "kl": kl_stat.detach(),
        "sq": sq_stat.detach(),
        "pa_loss": pa_loss_stat.detach(),
        "wm_loss": loss_wm.detach(),
        "n_valid": torch.tensor(n_valid, dtype=torch.long, device=dev),
        "b_seq": b_seq.detach(),
        "e_seq": e_seq.detach(),
    }


def bp_chunk_step(
    *,
    vae: PatchVAE,
    pa_encoder: PAEncoder | None,
    pa_predictor: PAPredictor | None,
    world_model: WorldModel,
    action_predictor: ActionPredictor,
    state: BPState,
    optimizers: Mapping[str, BoundOptimizer],
    sample: Mapping[str, Tensor],
    dt_step: float,
    beta: float = 1.0,
    precision: str = "fp32",
    glimpse_micro_batch: int = 256,
) -> dict[str, Tensor]:
    """Exact local-stage BP reference step matching ``SaccadePC`` on ``sample``.

    Supports both 4-D ``(L, ...)`` single-stream samples and 5-D ``(B_img, L, ...)``
    parallel-stream samples (micro-batching Stage 1 and Stage 2 across ``N = B_img * L``
    glimpses in slices of at most ``glimpse_micro_batch``).

    Computes all three stages from exact pre-update weights (with detached
    ``y_t`` entering PA and detached full-visible ``E_t`` entering Stage 3),
    commits ``state`` whenever ``mask.any()``, and steps Stage 3 optimizers
    only when ``(query_valid & mask).any()``.
    """
    if (pa_encoder is None) != (pa_predictor is None):
        raise ValueError(
            "pa_encoder and pa_predictor must both be provided or both None"
        )
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, not {precision!r}")
    if glimpse_micro_batch < 1:
        raise ValueError(f"glimpse_micro_batch must be >= 1, got {glimpse_micro_batch}")

    obs_ndim = sample["obs"].ndim
    if obs_ndim == 5:
        return _bp_chunk_step_batched(
            vae=vae,
            pa_encoder=pa_encoder,
            pa_predictor=pa_predictor,
            world_model=world_model,
            action_predictor=action_predictor,
            state=state,
            optimizers=optimizers,
            sample=sample,
            dt_step=dt_step,
            beta=beta,
            precision=precision,
            glimpse_micro_batch=glimpse_micro_batch,
        )
    if obs_ndim != 4:
        raise ValueError(
            f"sample['obs'] must be 4-D (L, 3, H, W) or 5-D (B_img, L, 3, H, W), "
            f"got {tuple(sample['obs'].shape)}"
        )

    amp_bf16 = precision == "bf16"
    dt = vae.log_sigma.dtype
    dev = vae.log_sigma.device
    valid = sample["mask"]
    has_valid_steps = bool(valid.any())
    length = sample["obs"].shape[0]
    d_vals = math.prod(sample["obs"].shape[1:])

    # 1. Stage 1 VAE (local beta-ELBO only).
    vae_params = [p for p in vae.parameters() if p.requires_grad]
    vae_frozen = len(vae_params) == 0
    if not vae_frozen and has_valid_steps:
        u_clean = torch.where(rows(valid, sample["u"]), sample["u"].to(dt), 0.0)
        eps_clean = torch.where(rows(valid, sample["eps"]), sample["eps"].to(dt), 0.0)
        n, weight = _count(valid, u_clean)
        per_n = n.clamp(min=1)
        with _autocast_ctx(dev, amp_bf16):
            mu_raw, lv_raw = vae.posterior(sample["obs"])
        mu, logvar = mu_raw.to(dt), lv_raw.to(dt)
        z = mu + (0.5 * logvar).exp() * eps_clean
        with _autocast_ctx(dev, amp_bf16):
            y_hat = vae.decode(z).to(dt)
        y_pix = (sample["obs"].to(dt) + u_clean) / LEVELS
        nll_b = torch.where(valid, gauss_nll(y_pix, y_hat, vae.log_sigma), 0.0)
        kl_b = torch.where(valid, gauss_kl(mu, logvar).flatten(1).sum(1), 0.0)
        loss_b = (
            nll_b
            if beta == 0.0
            else (nll_b + kl_b if beta == 1.0 else nll_b + beta * kl_b)
        )
        elbo_b = loss_b / d_vals
        energy_vae = weight * elbo_b.sum()
        g_vae = [
            g / length
            for g in torch.autograd.grad(energy_vae, vae_params, materialize_grads=True)
        ]
        elbo_stat = elbo_b.detach().sum() / per_n
        nll_stat = nll_b.detach().sum() / per_n
        kl_stat = kl_b.detach().sum() / per_n
        sq_stat = (
            torch.where(
                valid, (y_pix - y_hat.detach()).square().flatten(1).sum(1), 0.0
            ).sum()
            / per_n
        )
        y_tok = merge(mu.detach())
    else:
        g_vae = []
        elbo_stat = torch.zeros((), dtype=dt, device=dev)
        nll_stat = torch.zeros((), dtype=dt, device=dev)
        kl_stat = torch.zeros((), dtype=dt, device=dev)
        sq_stat = torch.zeros((), dtype=dt, device=dev)
        with torch.no_grad(), _autocast_ctx(dev, amp_bf16):
            y_tok = merge(vae.posterior(sample["obs"])[0].to(dt)).detach()

    # 2. Stage 2 PA (local masked prediction + full-visible detached E_t).
    g_pa_enc: list[Tensor] = []
    g_pa_pred: list[Tensor] = []
    pa_frozen = (
        pa_encoder is not None
        and not any(p.requires_grad for p in pa_encoder.parameters())
        and (
            pa_predictor is None
            or not any(p.requires_grad for p in pa_predictor.parameters())
        )
    )
    if pa_encoder is not None and pa_predictor is not None:
        pa_enc_params = [p for p in pa_encoder.parameters() if p.requires_grad]
        pa_pred_params = [p for p in pa_predictor.parameters() if p.requires_grad]
        if not pa_frozen and has_valid_steps:
            hidden = sample["pa_hidden"]
            n_pa, weight_pa = _count(valid, y_tok)
            with _autocast_ctx(dev, amp_bf16):
                h_enc = pa_encoder(y_tok, hidden).to(dt)
                h_ctx = torch.where(hidden[..., None], 0.0, h_enc)
                y_pred = pa_predictor(h_ctx, hidden).to(dt)
            scored = rows(valid, y_tok) & hidden[..., None]
            tgt_pa = torch.where(scored, y_tok, 0.0)
            sq_pa = (y_pred - tgt_pa).square().mean(-1)
            per_pa = torch.where(hidden, sq_pa, 0.0).sum(1) / hidden.sum(1).clamp(min=1)
            per_pa_valid = torch.where(valid, per_pa, 0.0)
            energy_pa = weight_pa * per_pa_valid.sum()
            pa_grads = torch.autograd.grad(
                energy_pa, [*pa_enc_params, *pa_pred_params], materialize_grads=True
            )
            n_enc_p = len(pa_enc_params)
            g_pa_enc = [g / length for g in pa_grads[:n_enc_p]]
            g_pa_pred = [g / length for g in pa_grads[n_enc_p:]]
            pa_loss_stat = per_pa_valid.detach().sum() / n_pa.clamp(min=1)
        else:
            pa_loss_stat = torch.zeros((), dtype=dt, device=dev)
        e_seq = encode_full(pa_encoder, y_tok, precision=precision)
    else:
        pa_loss_stat = torch.zeros((), dtype=dt, device=dev)
        e_seq = y_tok

    # 3. Stage 3 WorldModel + ActionPredictor.
    eff_query_valid = sample["query_valid"] & valid
    n_valid = int(eff_query_valid.sum())
    has_valid_queries = n_valid > 0

    b_hist, src_idx, e_tgt = _resolve_queries(
        state.ring, e_seq, sample["src_offset"], sample["tgt_offset"], eff_query_valid
    )

    wm_params = [p for p in world_model.parameters() if p.requires_grad]
    act_params = [p for p in action_predictor.parameters() if p.requires_grad]
    g_wm: list[Tensor] = []
    g_act: list[Tensor] = []
    next_b_state: tuple[Tensor, ...] | None = None

    use_trace = len(state.traces.traces) > 0
    if use_trace:
        assert isinstance(world_model, StatefulMinGRUStack)
        if length != 1:
            raise ValueError("bp_chunk_step with traces requires chunk_size == 1")
        with torch.no_grad():
            b_t, next_b_state, states_in = world_model.advance_traces(
                e_seq,
                sample["a"],
                state.b_state.tensors,
                state.traces.traces,
                reset=sample["reset"],
            )
        b_seq = b_t[None]
        if has_valid_queries:
            b_leaf = b_seq.detach().requires_grad_()
            use_live = eff_query_valid & (src_idx >= 0)
            b_q = torch.where(
                use_live[:, None], b_leaf[0, src_idx.clamp(min=0)], b_hist
            )
            a_q = torch.where(eff_query_valid[:, None], sample["target_action"], 0.0)
            delta_t = torch.where(eff_query_valid, sample["delta_t"], 0)
            with _autocast_ctx(dev, amp_bf16):
                pred = action_predictor(b_q, a_q, delta_t).to(dt)
            loss_wm = wm_loss(pred, e_tgt, eff_query_valid)
            g_b_seq, *g_act = torch.autograd.grad(
                loss_wm, [b_leaf, *act_params], materialize_grads=True
            )
            g_wm = world_model.trace_grads(
                e_seq, sample["a"], states_in, state.traces.traces, g_b_seq[0]
            )
        else:
            loss_wm = torch.zeros((), dtype=dt, device=dev)
    else:
        if isinstance(world_model, (StatefulMinGRUStack, SpatialSlotMinGRU)):
            with _autocast_ctx(dev, amp_bf16):
                b_seq_raw, next_b_state = world_model(
                    e_seq[None],
                    sample["a"][None],
                    state.b_state.tensors,
                    sample["reset"][None],
                )
            b_seq = b_seq_raw.to(dt)
        else:
            e_full, a_full, seg_full, prefix_len = _assemble_window_vit_inputs(
                state.ring, e_seq, sample["a"], sample["seg_id"], world_model.window
            )
            with _autocast_ctx(dev, amp_bf16):
                b_seq = world_model.forward_windows(
                    e_full, a_full, prefix_len=prefix_len, segment_ids=seg_full
                ).to(dt)

        if has_valid_queries:
            use_live = eff_query_valid & (src_idx >= 0)
            b_q = torch.where(use_live[:, None], b_seq[0, src_idx.clamp(min=0)], b_hist)
            a_q = torch.where(eff_query_valid[:, None], sample["target_action"], 0.0)
            delta_t = torch.where(eff_query_valid, sample["delta_t"], 0)
            with _autocast_ctx(dev, amp_bf16):
                pred = action_predictor(b_q, a_q, delta_t).to(dt)
            loss_wm = wm_loss(pred, e_tgt, eff_query_valid)
            wm_and_act = torch.autograd.grad(
                loss_wm, [*wm_params, *act_params], materialize_grads=True
            )
            n_wm_p = len(wm_params)
            g_wm = list(wm_and_act[:n_wm_p])
            g_act = list(wm_and_act[n_wm_p:])
        else:
            loss_wm = torch.zeros((), dtype=dt, device=dev)

    # 4. Commit persistent states & step optimizers simultaneously from pre-update grads.
    if has_valid_steps:
        if next_b_state is not None:
            state.b_state.set_(tuple(s.detach() for s in next_b_state))
        state.ring.append_(b_seq[0].detach(), sample["a"], e_seq, sample["seg_id"])

        if not vae_frozen:
            optimizers["vae"].step_(g_vae, dt_step)
        if pa_encoder is not None and pa_predictor is not None and not pa_frozen:
            optimizers["pa_enc"].step_(g_pa_enc, dt_step)
            optimizers["pa_pred"].step_(g_pa_pred, dt_step)
    if has_valid_queries:
        optimizers["wm"].step_(g_wm, dt_step)
        optimizers["act_pred"].step_(g_act, dt_step)

    return {
        "elbo": elbo_stat.detach(),
        "nll": nll_stat.detach(),
        "kl": kl_stat.detach(),
        "sq": sq_stat.detach(),
        "pa_loss": pa_loss_stat.detach(),
        "wm_loss": loss_wm.detach(),
        "n_valid": torch.tensor(n_valid, dtype=torch.long, device=dev),
        "b_seq": b_seq.detach(),
        "e_seq": e_seq.detach(),
    }
