"""The minGRU cell, its residual form for stacking, and the eligibility traces
that learn it through time online. ``MinGRU.scan`` and ``ResidualMinGRU.scan``
run a cell over a whole sequence of inputs at once (the matmuls over all the
steps together, the elementwise recurrence step by step), for a learner that
replays a window of frames. ``MinGRUStack`` is the stack of
``exp/video/dyn``'s dynamics (a minGRU, then residual minGRUs) run over
sequences from a zero state, read at its top."""

import contextvars
import importlib
import importlib.util
import math
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, override

import torch
from torch import nn

from mujou import Stateful

__all__ = [
    "MinGRU",
    "MinGRUStack",
    "MinGRUTrace",
    "ResidualMinGRU",
    "linear_scan",
    "triton_scan",
]

_ALLOW_TRITON: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_ALLOW_TRITON", default=True
)
_TRITON_LOCK = threading.Lock()
_TRITON_AVAILABLE: bool | None = None
_TRITON_KERNELS: tuple[Any, Any] | None = None
_tl: Any = None  # lazily imported triton.language for CUDA kernels


def _triton_available() -> bool:
    global _TRITON_AVAILABLE
    if _TRITON_AVAILABLE is None:
        try:
            _TRITON_AVAILABLE = importlib.util.find_spec("triton") is not None
        except ImportError, ValueError:
            _TRITON_AVAILABLE = False
    return _TRITON_AVAILABLE


def _ensure_triton_op() -> tuple[Any, Any]:
    """Lazily import ``triton`` and compile the strided scan kernels once."""
    global _TRITON_KERNELS, _tl
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    with _TRITON_LOCK:
        if _TRITON_KERNELS is not None:
            return _TRITON_KERNELS
        triton: Any = importlib.import_module("triton")
        _tl = importlib.import_module("triton.language")

        @triton.jit
        def _strided_scan_fwd_kernel(
            a_ptr,
            b_ptr,
            s0_ptr,
            out_ptr,
            T: _tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # lazy triton.language
            D: _tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # lazy triton.language
            sa_b,
            sa_t,
            sa_d,
            sb_b,
            sb_t,
            sb_d,
            ss_b,
            ss_d,
            so_b,
            so_t,
            so_d,
            BLOCK_D: _tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # lazy triton.language
        ):
            pid_b = _tl.program_id(0)
            pid_d = _tl.program_id(1)
            d_offs = pid_d * BLOCK_D + _tl.arange(0, BLOCK_D)
            mask = d_offs < D
            s = _tl.load(
                s0_ptr + pid_b * ss_b + d_offs * ss_d, mask=mask, other=0.0
            ).to(_tl.float32)
            a_base = a_ptr + pid_b * sa_b + d_offs * sa_d
            b_base = b_ptr + pid_b * sb_b + d_offs * sb_d
            o_base = out_ptr + pid_b * so_b + d_offs * so_d
            for t in range(T):
                a_t = _tl.load(a_base + t * sa_t, mask=mask, other=0.0).to(_tl.float32)
                b_t = _tl.load(b_base + t * sb_t, mask=mask, other=0.0).to(_tl.float32)
                s = a_t * s + b_t
                _tl.store(o_base + t * so_t, s, mask=mask)

        @triton.jit
        def _strided_scan_bwd_kernel(
            a_ptr,
            out_ptr,
            s0_ptr,
            grad_ptr,
            ga_ptr,
            gb_ptr,
            gs0_ptr,
            T: _tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # lazy triton.language
            D: _tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # lazy triton.language
            sa_b,
            sa_t,
            sa_d,
            so_b,
            so_t,
            so_d,
            ss_b,
            ss_d,
            sg_b,
            sg_t,
            sg_d,
            BLOCK_D: _tl.constexpr,  # pyright: ignore[reportInvalidTypeForm]  # lazy triton.language
        ):
            pid_b = _tl.program_id(0)
            pid_d = _tl.program_id(1)
            d_offs = pid_d * BLOCK_D + _tl.arange(0, BLOCK_D)
            mask = d_offs < D
            adj = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
            a_next = _tl.zeros((BLOCK_D,), dtype=_tl.float32)

            a_base = a_ptr + pid_b * sa_b + d_offs * sa_d
            o_base = out_ptr + pid_b * so_b + d_offs * so_d
            g_base = grad_ptr + pid_b * sg_b + d_offs * sg_d
            # ga, gb are contiguous (B, T, D).
            ga_base = ga_ptr + pid_b * (T * D) + d_offs
            gb_base = gb_ptr + pid_b * (T * D) + d_offs

            for rev in range(T):
                t = T - 1 - rev
                g_t = _tl.load(g_base + t * sg_t, mask=mask, other=0.0).to(_tl.float32)
                adj = g_t + a_next * adj
                _tl.store(gb_base + t * D, adj, mask=mask)
                if t > 0:
                    s_prev = _tl.load(o_base + (t - 1) * so_t, mask=mask, other=0.0).to(
                        _tl.float32
                    )
                else:
                    s_prev = _tl.load(
                        s0_ptr + pid_b * ss_b + d_offs * ss_d, mask=mask, other=0.0
                    ).to(_tl.float32)
                _tl.store(ga_base + t * D, adj * s_prev, mask=mask)
                a_next = _tl.load(a_base + t * sa_t, mask=mask, other=0.0).to(
                    _tl.float32
                )
            _tl.store(gs0_ptr + pid_b * D + d_offs, a_next * adj, mask=mask)

        _TRITON_KERNELS = (_strided_scan_fwd_kernel, _strided_scan_bwd_kernel)
        return _TRITON_KERNELS


def _flatten_seq(x: torch.Tensor) -> torch.Tensor:
    lead = x.shape[:-2]
    if not lead:
        return x.unsqueeze(0)
    if len(lead) == 1:
        return x
    t_len, d_dim = x.shape[-2], x.shape[-1]
    batch = math.prod(lead)
    try:
        return x.view(batch, t_len, d_dim)
    except RuntimeError:
        return x.reshape(batch, t_len, d_dim)


def _flatten_state(s: torch.Tensor) -> torch.Tensor:
    lead = s.shape[:-1]
    if not lead:
        return s.unsqueeze(0)
    if len(lead) == 1:
        return s
    d_dim = s.shape[-1]
    batch = math.prod(lead)
    try:
        return s.view(batch, d_dim)
    except RuntimeError:
        return s.reshape(batch, d_dim)


@torch.library.custom_op("mujou_lib::linear_scan_fwd", mutates_args=())
def _op_scan_fwd(a: torch.Tensor, b: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
    lead = a.shape[:-2]
    t_len, d_dim = a.shape[-2], a.shape[-1]
    batch = math.prod(lead) if lead else 1
    out = torch.empty((batch, t_len, d_dim), dtype=b.dtype, device=b.device)
    if batch > 0 and t_len > 0 and d_dim > 0:
        a3 = _flatten_seq(a)
        b3 = _flatten_seq(b)
        s2 = _flatten_state(s0)
        fwd_kernel, _ = _ensure_triton_op()
        block_d = 256
        grid = (batch, (d_dim + block_d - 1) // block_d)
        fwd_kernel[grid](
            a3,
            b3,
            s2,
            out,
            T=t_len,
            D=d_dim,
            sa_b=a3.stride(0),
            sa_t=a3.stride(1),
            sa_d=a3.stride(2),
            sb_b=b3.stride(0),
            sb_t=b3.stride(1),
            sb_d=b3.stride(2),
            ss_b=s2.stride(0),
            ss_d=s2.stride(1),
            so_b=out.stride(0),
            so_t=out.stride(1),
            so_d=out.stride(2),
            BLOCK_D=block_d,
        )
    return out.reshape(*lead, t_len, d_dim)


@_op_scan_fwd.register_fake
def _op_scan_fwd_fake(
    a: torch.Tensor, b: torch.Tensor, s0: torch.Tensor
) -> torch.Tensor:
    return torch.empty(b.shape, dtype=b.dtype, device=b.device)


@torch.library.custom_op("mujou_lib::linear_scan_bwd", mutates_args=())
def _op_scan_bwd(
    a: torch.Tensor, out: torch.Tensor, s0: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lead = a.shape[:-2]
    t_len, d_dim = a.shape[-2], a.shape[-1]
    batch = math.prod(lead) if lead else 1
    ga = torch.empty((batch, t_len, d_dim), dtype=a.dtype, device=a.device)
    gb = torch.empty((batch, t_len, d_dim), dtype=out.dtype, device=out.device)
    gs0 = (
        torch.empty((batch, d_dim), dtype=s0.dtype, device=s0.device)
        if t_len > 0
        else torch.zeros((batch, d_dim), dtype=s0.dtype, device=s0.device)
    )
    if batch > 0 and t_len > 0 and d_dim > 0:
        a3 = _flatten_seq(a)
        o3 = _flatten_seq(out)
        s2 = _flatten_state(s0)
        g3 = _flatten_seq(grad)
        _, bwd_kernel = _ensure_triton_op()
        block_d = 256
        grid = (batch, (d_dim + block_d - 1) // block_d)
        bwd_kernel[grid](
            a3,
            o3,
            s2,
            g3,
            ga,
            gb,
            gs0,
            T=t_len,
            D=d_dim,
            sa_b=a3.stride(0),
            sa_t=a3.stride(1),
            sa_d=a3.stride(2),
            so_b=o3.stride(0),
            so_t=o3.stride(1),
            so_d=o3.stride(2),
            ss_b=s2.stride(0),
            ss_d=s2.stride(1),
            sg_b=g3.stride(0),
            sg_t=g3.stride(1),
            sg_d=g3.stride(2),
            BLOCK_D=block_d,
        )
    return (
        ga.reshape(*lead, t_len, d_dim),
        gb.reshape(*lead, t_len, d_dim),
        gs0.reshape(*lead, d_dim),
    )


@_op_scan_bwd.register_fake
def _op_scan_bwd_fake(
    a: torch.Tensor, out: torch.Tensor, s0: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(a.shape, dtype=a.dtype, device=a.device),
        torch.empty(out.shape, dtype=out.dtype, device=out.device),
        torch.empty(s0.shape, dtype=s0.dtype, device=s0.device),
    )


def _setup_scan_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    a, _b, s0 = inputs
    ctx.save_for_backward(a, output, s0)


def _scan_bwd(
    ctx: Any, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a, out, s0 = ctx.saved_tensors
    return _op_scan_bwd(a, out, s0, grad)


_op_scan_fwd.register_autograd(_scan_bwd, setup_context=_setup_scan_ctx)


class _LinearScan(torch.autograd.Function):
    r"""$s_t = a_t \odot s_{t-1} + b_t$ over the time axis 0, with the
    backward of its adjoint recurrence $\bar s_t = G_t + a_{t+1} \odot
    \bar s_{t+1}$: $\bar b_t = \bar s_t$, $\bar a_t = \bar s_t \odot
    s_{t-1}$, $\bar s_0 = a_1 \odot \bar s_1$ (one fused kernel per step
    each way, instead of the graph of every step)."""

    @staticmethod
    @override
    def forward(ctx: Any, a: torch.Tensor, b: torch.Tensor, s0: torch.Tensor) -> Any:
        out = torch.empty_like(b)
        s = s0
        for t in range(a.shape[0]):
            s = torch.addcmul(b[t], a[t], s, out=out[t])
        ctx.save_for_backward(a, out, s0)
        return out

    @staticmethod
    @override
    def backward(ctx: Any, *grads: torch.Tensor) -> Any:
        (grad,) = grads
        a, out, s0 = ctx.saved_tensors
        adj = torch.empty_like(grad)  # the adjoint of each s_t
        adj[-1] = grad[-1]
        for t in range(a.shape[0] - 2, -1, -1):
            # its own gradient and that through s_{t+1}
            torch.addcmul(grad[t], a[t + 1], adj[t + 1], out=adj[t])
        prev = torch.cat([s0.unsqueeze(0), out[:-1]])  # s_{t-1}
        return adj * prev, adj, a[0] * adj[0]


@contextmanager
def triton_scan(enabled: bool = True) -> Iterator[None]:
    """Enable or disable Triton ``linear_scan`` dispatch within this context."""
    token = _ALLOW_TRITON.set(enabled)
    try:
        yield
    finally:
        _ALLOW_TRITON.reset(token)


def linear_scan(a: torch.Tensor, b: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
    r"""$s_t = a_t \odot s_{t-1} + b_t$ for $t = 1..T$ from $s_0$ = ``s0``
    ``(*batch, d)``, with ``a`` and ``b`` ``(*batch, T, d)``: the states
    $s_1..s_T$ ``(*batch, T, d)``, differentiable in ``a``, ``b`` and
    ``s0``."""
    if a.shape[-2] == 0:
        return ((a[..., :0, :] + b[..., :0, :]) * s0.unsqueeze(-2)).to(dtype=b.dtype)
    if (
        _ALLOW_TRITON.get()
        and a.is_cuda
        and b.is_cuda
        and s0.is_cuda
        and a.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and b.dtype == a.dtype
        and s0.dtype == a.dtype
        and _triton_available()
    ):
        return _op_scan_fwd(a, b, s0)
    out = _LinearScan.apply(
        a.movedim(-2, 0).contiguous(), b.movedim(-2, 0).contiguous(), s0
    )
    return out.movedim(0, -2)


class MinGRU(nn.Module):
    r"""$u = \sigma(W_u z)$, $\tilde s = W_s z$,
    $s = (1 - u) \odot s_\text{prev} + u \odot \tilde s$ (Feng et al. 2024, the
    sequential form)."""

    def __init__(self, d_z: int, d_s: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_z, d_s)  # W_u
        self.candidate = nn.Linear(d_z, d_s)  # W_s

    @override
    def forward(self, z: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        u = torch.sigmoid(self.gate(z))
        return (1 - u) * s_prev + u * self.candidate(z)

    def scan(self, z: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        r"""The states $s_1..s_T$ ``(*batch, T, d_s)`` of the inputs $z_0..
        z_{T-1}$ ``(*batch, T, d_z)`` from $s_0$ = ``s0`` ``(*batch, d_s)``:
        ``forward`` step after step, with $u$ and $\tilde s$ of all the steps
        in one matmul each."""
        u = torch.sigmoid(self.gate(z))
        return linear_scan(1 - u, u * self.candidate(z), s0)


class ResidualMinGRU(nn.Module):
    r"""A layer of minGRU on top of another: $y = x + h$ with
    $h = \mathrm{minGRU}(\mathrm{GELU}(x), h_\text{prev})$, both of width ``d``.
    Its state is $h = y - x$."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.cell = MinGRU(d, d)

    @override
    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return x + self.cell(nn.functional.gelu(x), h_prev)

    def scan(self, x: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        r"""The outputs $y_1..y_T$ ``(*batch, T, d)`` of the inputs ``x``
        ``(*batch, T, d)`` from the state $h_0$ = ``h0`` ``(*batch, d)``:
        ``forward`` step after step (``MinGRU.scan``)."""
        return x + self.cell.scan(nn.functional.gelu(x), h0)


class MinGRUStack(nn.Module):
    r"""``layers`` minGRUs of width ``d``: $y_1 = s = \mathrm{minGRU}(x,
    s_\text{prev})$ of the input (``d_in -> d``), then ``layers - 1``
    ``ResidualMinGRU`` $y_{l+1} = y_l + \mathrm{minGRU}(\mathrm{GELU}(y_l),
    h_\text{prev})$; the output is the top $y_L$ (``exp/video/dyn``'s
    ``DynamicsStack`` read by its ``Top``)."""

    def __init__(self, d_in: int, d: int, layers: int) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError(f"a stack has at least 1 layer, got {layers}")
        self.first = MinGRU(d_in, d)
        self.rest = nn.ModuleList(ResidualMinGRU(d) for _ in range(layers - 1))
        self.d = d

    def scan(self, x: torch.Tensor) -> torch.Tensor:
        """The tops $y_L$ ``(*batch, T, d)`` of the inputs ``x`` ``(*batch,
        T, d_in)``, every layer's state starting at 0."""
        zero = x.new_zeros(*x.shape[:-2], self.d)
        y = self.first.scan(x, zero)
        for layer in self.rest:
            assert isinstance(layer, ResidualMinGRU)
            y = layer.scan(y, zero)
        return y


class MinGRUTrace(Stateful):
    r"""The eligibility traces $e_k = \partial s_k / \partial \theta$ of a
    ``MinGRU`` through its own state, with its inputs held: real-time recurrent
    learning, exact as the recurrence is diagonal in $s$.

    With $a = W_u x + b_u$, $u = \sigma(a)$, $c = W_s x + b_s$ and
    $s_k = (1 - u) \odot s_{k-1} + u \odot c$, each row $i$ of a weight moves
    only $s_i$:

    $$
    e^{W_u}_{k,ij} = (1 - u_i)\, e^{W_u}_{k-1,ij} + u_i (1 - u_i)(c_i - s_{k-1,i})\, x_j,
    \qquad
    e^{W_s}_{k,ij} = (1 - u_i)\, e^{W_s}_{k-1,ij} + u_i\, x_j,
    $$

    and the biases with $x_j = 1$. Each sample of the ``batch`` has its own
    traces, of the size of the weights. ``grads(delta)`` is
    $\sum_i \delta_i e_{k,i\cdot}$ summed over the batch: the gradient of
    $\delta \cdot s_k$ through all the steps since the last reset.

    It is a ``mujou.Stateful``: a node that holds it keeps the traces in its
    state, so a run resumed from ``run.state_dict()`` goes on with them.
    """

    def __init__(self, cell: MinGRU, batch: tuple[int, ...]) -> None:
        self._cell = cell
        w = cell.gate.weight
        d_s, d_x = w.shape
        self._e_wu = w.new_zeros(*batch, d_s, d_x)
        self._e_bu = w.new_zeros(*batch, d_s)
        self._e_ws = w.new_zeros(*batch, d_s, d_x)
        self._e_bs = w.new_zeros(*batch, d_s)

    @torch.no_grad()
    def step_(self, x: torch.Tensor, s_prev: torch.Tensor) -> None:
        """Move the traces to $s_k$ = ``cell(x, s_prev)``, at the cell's
        current weights."""
        u = torch.sigmoid(self._cell.gate(x))
        c = self._cell.candidate(x)
        keep = 1 - u
        du = u * keep * (c - s_prev)  # ds/da
        outer = x.unsqueeze(-2)  # (..., 1, d_x)
        self._e_wu.mul_(keep.unsqueeze(-1)).add_(du.unsqueeze(-1) * outer)
        self._e_bu.mul_(keep).add_(du)
        self._e_ws.mul_(keep.unsqueeze(-1)).add_(u.unsqueeze(-1) * outer)
        self._e_bs.mul_(keep).add_(u)

    @torch.no_grad()
    def reset_(self, which: torch.Tensor) -> None:
        """Zero the traces of the samples where ``which`` (``batch``) holds:
        their state starts again from 0."""
        for e in (self._e_wu, self._e_ws):
            e.masked_fill_(which[..., None, None], 0.0)
        for e in (self._e_bu, self._e_bs):
            e.masked_fill_(which[..., None], 0.0)

    @torch.no_grad()
    def grads(self, delta: torch.Tensor) -> list[torch.Tensor]:
        r"""The gradients of $\delta \cdot s_k$ (``delta``: ``(*batch, d_s)``)
        for the parameters of the cell, in their order, summed over the batch."""
        d = delta.reshape(-1, delta.shape[-1])
        n = d.shape[0]
        e_wu = self._e_wu.reshape(n, *self._e_wu.shape[-2:])
        e_ws = self._e_ws.reshape(n, *self._e_ws.shape[-2:])
        return [
            torch.einsum("bi,bij->ij", d, e_wu),
            (d * self._e_bu.reshape(n, -1)).sum(0),
            torch.einsum("bi,bij->ij", d, e_ws),
            (d * self._e_bs.reshape(n, -1)).sum(0),
        ]

    @override
    def state_dict(self) -> dict[str, torch.Tensor]:
        """The traces (sharing memory with the trace's)."""
        return {
            "e_wu": self._e_wu,
            "e_bu": self._e_bu,
            "e_ws": self._e_ws,
            "e_bs": self._e_bs,
        }

    @override
    def load_state_dict(self, state: Mapping[str, torch.Tensor], /) -> None:
        """Copy the traces of ``state`` into this trace's (of the same shapes;
        any device)."""
        with torch.no_grad():
            for name, mine in self.state_dict().items():
                mine.copy_(state[name])
