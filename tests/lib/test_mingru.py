import subprocess
import sys

import pytest
import torch

from exp.lib.mingru import (
    MinGRU,
    MinGRUStack,
    MinGRUTrace,
    ResidualMinGRU,
    _flatten_seq,
    _flatten_state,
    _LinearScan,
    _op_scan_bwd,
    _triton_available,
    linear_scan,
    triton_scan,
)


def _bptt(cell: MinGRU, xs: torch.Tensor, deltas: torch.Tensor) -> list[torch.Tensor]:
    """The gradient of sum_k deltas_k . s_k by BP through the state, with the
    inputs held: the oracle of the trace."""
    s = torch.zeros(*xs.shape[1:-1], cell.gate.out_features)
    total = torch.zeros(())
    for x, d in zip(xs, deltas, strict=True):
        s = cell(x, s)
        total = total + (d * s).sum()
    return list(torch.autograd.grad(total, list(cell.parameters())))


class TestMinGRUTrace:
    @pytest.mark.parametrize("batch", [(), (3,)], ids=["one", "batch"])
    def test_it_is_bp_through_the_state(self, batch):
        """With fixed weights, the sum over steps of grads(delta_k) after each
        step is the gradient of sum_k delta_k . s_k by BP through time, the
        inputs held (the recurrence is diagonal in s, so RTRL is exact)."""
        torch.manual_seed(0)
        cell = MinGRU(4, 5)
        xs = torch.randn(6, *batch, 4)
        deltas = torch.randn(6, *batch, 5)
        trace = MinGRUTrace(cell, batch)
        s = torch.zeros(*batch, 5)
        got = [torch.zeros_like(p) for p in cell.parameters()]
        for x, d in zip(xs, deltas, strict=True):
            with torch.no_grad():
                trace.step_(x, s)
                s = cell(x, s)
            got = [g + h for g, h in zip(got, trace.grads(d), strict=True)]
        want = _bptt(cell, xs, deltas)
        for g, w in zip(got, want, strict=True):
            torch.testing.assert_close(g, w, rtol=1e-5, atol=1e-6)

    def test_a_reset_forgets_the_past(self):
        """A stream that resets starts from s = 0: its trace after the step is
        that of a sequence that starts there."""
        torch.manual_seed(1)
        cell = MinGRU(3, 4)
        xs = torch.randn(4, 2, 3)
        trace = MinGRUTrace(cell, (2,))
        s = torch.zeros(2, 4)
        with torch.no_grad():
            for x in xs[:3]:
                trace.step_(x, s)
                s = cell(x, s)
            reset = torch.tensor([True, False])
            trace.reset_(reset)
            s = torch.where(reset[:, None], 0.0, s)
            trace.step_(xs[3], s)
        d = torch.tensor([[1.0, -1.0, 0.5, 2.0], [0.0, 0.0, 0.0, 0.0]])
        want = _bptt(cell, xs[3:, :1], d[None, :1])  # stream 0 from xs[3] only
        for g, w in zip(trace.grads(d), want, strict=True):
            torch.testing.assert_close(g, w, rtol=1e-5, atol=1e-6)

    def test_the_residual_layer_traces_its_cell_on_gelu_of_its_input(self):
        """For y = x + minGRU(GELU(x), h), dy/dtheta = dh/dtheta: the trace of
        the cell on GELU(x) is BP through h with x held."""
        torch.manual_seed(2)
        layer = ResidualMinGRU(4)
        xs = torch.randn(5, 4)
        deltas = torch.randn(5, 4)
        trace = MinGRUTrace(layer.cell, ())
        h = torch.zeros(4)
        got = [torch.zeros_like(p) for p in layer.parameters()]
        total = torch.zeros(())
        h_bp = torch.zeros(4)
        for x, d in zip(xs, deltas, strict=True):
            with torch.no_grad():
                trace.step_(torch.nn.functional.gelu(x), h)
                h = layer(x, h) - x
            got = [g + t for g, t in zip(got, trace.grads(d), strict=True)]
            y = layer(x, h_bp)
            h_bp = y - x
            total = total + (d * y).sum()
        want = torch.autograd.grad(total, list(layer.parameters()))
        for g, w in zip(got, want, strict=True):
            torch.testing.assert_close(g, w, rtol=1e-5, atol=1e-6)

    def test_a_trace_restored_from_its_state_goes_on_as_the_original(self):
        """Traced 3 steps, its ``state_dict`` copied (as a run copies a node's
        state) into a new trace of the same cell, then both traced 3 more
        steps: the gradients are the same bits; a trace started anew is not."""
        torch.manual_seed(3)
        cell = MinGRU(3, 4)
        xs = torch.randn(6, 2, 3)
        delta = torch.randn(2, 4)
        trace = MinGRUTrace(cell, (2,))
        s = torch.zeros(2, 4)
        with torch.no_grad():
            for x in xs[:3]:
                trace.step_(x, s)
                s = cell(x, s)
        saved = {k: v.clone() for k, v in trace.state_dict().items()}
        restored = MinGRUTrace(cell, (2,))
        restored.load_state_dict(saved)
        anew = MinGRUTrace(cell, (2,))
        with torch.no_grad():
            for x in xs[3:]:
                for t in (trace, restored, anew):
                    t.step_(x, s)
                s = cell(x, s)
        for a, b in zip(trace.grads(delta), restored.grads(delta), strict=True):
            assert torch.equal(a, b)
        assert not all(
            torch.equal(a, b)
            for a, b in zip(trace.grads(delta), anew.grads(delta), strict=True)
        )

    def test_loading_keeps_none_of_the_tensors_given(self):
        """``load_state_dict`` copies: changing the given tensors afterwards
        does not change the trace."""
        cell = MinGRU(2, 3)
        trace = MinGRUTrace(cell, ())
        given = {k: torch.ones_like(v) for k, v in trace.state_dict().items()}
        trace.load_state_dict(given)
        for v in given.values():
            v.zero_()
        assert all(bool((v == 1).all()) for v in trace.state_dict().values())


def _steps(module, xs: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
    """``module``'s forward step after step over the axis -2 of ``xs``."""
    out, s = [], s0
    for t in range(xs.shape[-2]):
        y = module(xs[..., t, :], s)
        out.append(y)
        s = y - xs[..., t, :] if isinstance(module, ResidualMinGRU) else y
    return torch.stack(out, -2)


class TestScan:
    @pytest.mark.parametrize("residual", [False, True], ids=["cell", "residual"])
    @pytest.mark.parametrize("batch", [(), (3,), (2, 3)], ids=["one", "b", "bb"])
    @pytest.mark.parametrize("zero", [True, False], ids=["s0=0", "s0"])
    def test_it_is_the_steps_in_value_and_in_every_gradient(
        self, residual, batch, zero
    ):
        """``scan`` is ``forward`` step after step (carrying the state, ``h =
        y - x`` for the residual layer): the same outputs, and the same
        gradients of a random linear function of them for the inputs, the
        initial state and every parameter, to 1e-12 in float64."""
        torch.manual_seed(3)
        d = 5
        module = (ResidualMinGRU(d) if residual else MinGRU(4, d)).double()
        d_in = d if residual else 4
        xs = torch.randn(*batch, 7, d_in, dtype=torch.float64, requires_grad=True)
        s0 = torch.randn(*batch, d, dtype=torch.float64)
        if zero:
            s0 = torch.zeros_like(s0)
        s0.requires_grad_()
        weight = torch.randn(*batch, 7, d, dtype=torch.float64)
        params = list(module.parameters())
        got, want = module.scan(xs, s0), _steps(module, xs, s0)
        torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
        g_got = torch.autograd.grad((got * weight).sum(), [xs, s0, *params])
        g_want = torch.autograd.grad((want * weight).sum(), [xs, s0, *params])
        for a, b in zip(g_got, g_want, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


class TestMinGRUStack:
    @pytest.mark.parametrize("layers", [1, 2, 3])
    def test_the_scan_is_the_cells_step_by_step(self, layers):
        """The stack's scan is its cells run step after step from 0: the
        minGRU's state, then each residual layer on the one below
        (``exp/video/dyn``'s ``DynamicsStack`` read at its top)."""
        torch.manual_seed(2)
        stack = MinGRUStack(3, 5, layers)
        x = torch.randn(2, 7, 3)
        s = torch.zeros(2, 5)
        hs = [torch.zeros(2, 5) for _ in range(layers - 1)]
        want = []
        for t in range(7):
            s = stack.first(x[:, t], s)
            y = s
            for i, layer in enumerate(stack.rest):
                y_next = layer(y, hs[i])
                hs[i] = y_next - y
                y = y_next
            want.append(y)
        torch.testing.assert_close(stack.scan(x), torch.stack(want, 1))

    def test_no_layer_is_an_error(self):
        with pytest.raises(ValueError, match="at least 1 layer"):
            MinGRUStack(3, 5, 0)


def _reference_linear_scan(
    a: torch.Tensor, b: torch.Tensor, s0: torch.Tensor
) -> torch.Tensor:
    """Naive step-by-step recurrence s_t = a_t * s_{t-1} + b_t over axis -2."""
    out = []
    s = s0
    for t in range(a.shape[-2]):
        s = a[..., t, :] * s + b[..., t, :]
        out.append(s)
    return torch.stack(out, dim=-2)


class TestLinearScanEdgeAndStrided:
    @pytest.mark.parametrize("batch", [(), (3,), (2, 3)], ids=["one", "b", "bb"])
    def test_t_zero_boundary_forward_and_backward(self, batch: tuple[int, ...]):
        d = 5
        a = torch.randn(*batch, 0, d, dtype=torch.float64, requires_grad=True)
        b = torch.randn(*batch, 0, d, dtype=torch.float64, requires_grad=True)
        s0 = torch.randn(*batch, d, dtype=torch.float64, requires_grad=True)

        out = linear_scan(a, b, s0)
        assert out.shape == (*batch, 0, d)
        assert out.dtype == torch.float64
        assert out.requires_grad
        assert out.grad_fn is not None

        ga, gb, gs0 = torch.autograd.grad(out.sum(), [a, b, s0])
        assert ga.shape == a.shape
        assert gb.shape == b.shape
        assert gs0.shape == s0.shape
        assert torch.equal(gs0, torch.zeros_like(s0))

        stack = MinGRUStack(4, d, layers=2).double()
        x_empty = torch.randn(*batch, 0, 4, dtype=torch.float64, requires_grad=True)
        y_empty = stack.scan(x_empty)
        assert y_empty.shape == (*batch, 0, d)
        assert y_empty.grad_fn is not None
        (gx,) = torch.autograd.grad(y_empty.sum(), [x_empty])
        assert gx.shape == x_empty.shape

    def test_flatten_seq_and_state_leading_dims_and_non_contiguous(self):
        # 0D batch -> unsqueeze(0)
        x0 = torch.randn(4, 5)
        s0 = torch.randn(5)
        assert torch.equal(_flatten_seq(x0), x0.unsqueeze(0))
        assert torch.equal(_flatten_state(s0), s0.unsqueeze(0))

        # 1D batch -> identity
        x1 = torch.randn(3, 4, 5)
        s1 = torch.randn(3, 5)
        assert _flatten_seq(x1) is x1
        assert _flatten_state(s1) is s1

        # Multi-dim contiguous -> exact flattened view
        x2 = torch.randn(2, 3, 4, 5)
        s2 = torch.randn(2, 3, 5)
        assert torch.equal(_flatten_seq(x2), x2.reshape(6, 4, 5))
        assert torch.equal(_flatten_state(s2), s2.reshape(6, 5))

        # Multi-dim non-contiguous (view fails, reshape fallback succeeds)
        x_nc = torch.randn(3, 2, 4, 5).permute(1, 0, 2, 3)
        s_nc = torch.randn(3, 2, 5).permute(1, 0, 2)
        assert not x_nc.is_contiguous()
        assert not s_nc.is_contiguous()
        assert torch.equal(_flatten_seq(x_nc), x_nc.reshape(6, 4, 5))
        assert torch.equal(_flatten_state(s_nc), s_nc.reshape(6, 5))

    @pytest.mark.parametrize("kind", ["transposed", "sliced", "multidim_permuted"])
    def test_non_contiguous_strided_float64_parity(self, kind: str):
        torch.manual_seed(17)
        if kind == "transposed":
            # Shape (3, 7, 5) via (T, B, D).transpose(0, 1)
            a_base = torch.sigmoid(
                torch.randn(7, 3, 5, dtype=torch.float64)
            ).requires_grad_(True)
            b_base = torch.randn(7, 3, 5, dtype=torch.float64, requires_grad=True)
            s_base = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
            a = a_base.transpose(0, 1)
            b = b_base.transpose(0, 1)
            s0 = s_base.transpose(0, 1)
            w = torch.randn(3, 7, 5, dtype=torch.float64)
        elif kind == "sliced":
            a_base = torch.sigmoid(
                torch.randn(4, 14, 10, dtype=torch.float64)
            ).requires_grad_(True)
            b_base = torch.randn(4, 14, 10, dtype=torch.float64, requires_grad=True)
            s_base = torch.randn(4, 10, dtype=torch.float64, requires_grad=True)
            a = a_base[::2, 1::2, ::2]
            b = b_base[1::2, ::2, 1::2]
            s0 = s_base[::2, ::2]
            w = torch.randn(2, 7, 5, dtype=torch.float64)
        else:
            a_base = torch.sigmoid(
                torch.randn(3, 2, 6, 5, dtype=torch.float64)
            ).requires_grad_(True)
            b_base = torch.randn(3, 2, 6, 5, dtype=torch.float64, requires_grad=True)
            s_base = torch.randn(3, 2, 5, dtype=torch.float64, requires_grad=True)
            a = a_base.permute(1, 0, 2, 3)
            b = b_base.permute(1, 0, 2, 3)
            s0 = s_base.permute(1, 0, 2)
            w = torch.randn(2, 3, 6, 5, dtype=torch.float64)

        assert not a.is_contiguous()
        assert not b.is_contiguous()
        assert not s0.is_contiguous()

        got = linear_scan(a, b, s0)
        want = _reference_linear_scan(a, b, s0)
        torch.testing.assert_close(got, want, rtol=0, atol=1e-12)

        g_got = torch.autograd.grad((got * w).sum(), [a_base, b_base, s_base])
        g_want = torch.autograd.grad((want * w).sum(), [a_base, b_base, s_base])
        for gg, gw in zip(g_got, g_want, strict=True):
            torch.testing.assert_close(gg, gw, rtol=0, atol=1e-12)

    def test_import_keeps_dynamo_and_triton_unloaded_in_subprocess(self):
        code = "\n".join(
            [
                "import sys, torch",
                "from exp.lib.provenance import assert_free_threaded",
                "import exp.lib.mingru as mg",
                "a = torch.full((2, 4, 3), 0.5)",
                "b = torch.ones((2, 4, 3))",
                "s0 = torch.zeros((2, 3))",
                "y = mg.linear_scan(a, b, s0)",
                "assert y.shape == (2, 4, 3)",
                "assert 'torch._dynamo' not in sys.modules, 'torch._dynamo loaded'",
                "assert 'triton' not in sys.modules, 'triton loaded'",
                "assert_free_threaded('mingru_import')",
            ]
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"stderr: {res.stderr}\nstdout: {res.stdout}"

    def test_triton_scan_context_manager_and_empty_bwd_zero_gs0(self):
        a = torch.sigmoid(torch.randn(2, 4, 5))
        b = torch.randn(2, 4, 5)
        s0 = torch.randn(2, 5)
        with triton_scan(False):
            y_off = linear_scan(a, b, s0)
            with triton_scan(True):
                y_nested = linear_scan(a, b, s0)
        torch.testing.assert_close(y_off, y_nested)

        # Direct custom_op backward with T == 0 must zero-initialize gs0.
        a0 = torch.empty(2, 0, 5)
        o0 = torch.empty(2, 0, 5)
        s0_z = torch.randn(2, 5)
        g0 = torch.empty(2, 0, 5)
        ga, gb, gs0 = _op_scan_bwd(a0, o0, s0_z, g0)
        assert ga.shape == (2, 0, 5)
        assert gb.shape == (2, 0, 5)
        assert torch.equal(gs0, torch.zeros_like(s0_z))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestLinearScanCudaTriton:
    @pytest.mark.parametrize(
        "dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"]
    )
    def test_triton_parity_vs_linear_scan_oracle(self, dtype: torch.dtype):
        if not _triton_available():
            pytest.skip("Triton not available")
        torch.manual_seed(23)
        dev = torch.device("cuda")
        a = (
            torch.sigmoid(torch.randn(3, 17, 300, device=dev, dtype=dtype))
            .detach()
            .requires_grad_(True)
        )
        b = torch.randn(3, 17, 300, device=dev, dtype=dtype, requires_grad=True)
        s0 = torch.randn(3, 300, device=dev, dtype=dtype, requires_grad=True)
        w = torch.randn(3, 17, 300, device=dev, dtype=dtype)

        got = linear_scan(a, b, s0)

        a_ref = a.detach().clone().requires_grad_(True)
        b_ref = b.detach().clone().requires_grad_(True)
        s0_ref = s0.detach().clone().requires_grad_(True)
        want = _LinearScan.apply(
            a_ref.movedim(-2, 0).contiguous(),
            b_ref.movedim(-2, 0).contiguous(),
            s0_ref,
        ).movedim(0, -2)

        tol = 1e-5 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(got, want, rtol=tol, atol=tol)

        g_got = torch.autograd.grad((got * w).sum(), [a, b, s0])
        g_want = torch.autograd.grad((want * w).sum(), [a_ref, b_ref, s0_ref])
        for gg, gw in zip(g_got, g_want, strict=True):
            torch.testing.assert_close(gg, gw, rtol=tol, atol=tol)

    def test_triton_non_contiguous_strided_fp32_parity(self):
        if not _triton_available():
            pytest.skip("Triton not available")
        torch.manual_seed(29)
        dev = torch.device("cuda")
        a_base = (
            torch.sigmoid(torch.randn(15, 6, 128, device=dev, dtype=torch.float32))
            .detach()
            .requires_grad_(True)
        )
        b_base = torch.randn(
            15, 6, 128, device=dev, dtype=torch.float32, requires_grad=True
        )
        s_base = torch.randn(
            128, 6, device=dev, dtype=torch.float32, requires_grad=True
        )

        a = a_base[::2, 1::2, ::2].transpose(0, 1)
        b = b_base[::2, ::2, 1::2].transpose(0, 1)
        s0 = s_base[::2, ::2].transpose(0, 1)
        assert not a.is_contiguous()
        assert not b.is_contiguous()
        assert not s0.is_contiguous()

        got = linear_scan(a, b, s0)
        want = _LinearScan.apply(
            a.detach().movedim(-2, 0).contiguous(),
            b.detach().movedim(-2, 0).contiguous(),
            s0.detach().contiguous(),
        ).movedim(0, -2)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

        w = torch.randn_like(got)
        a_ref = a.detach().clone().requires_grad_(True)
        b_ref = b.detach().clone().requires_grad_(True)
        s0_ref = s0.detach().clone().requires_grad_(True)
        want_grad_out = _LinearScan.apply(
            a_ref.movedim(-2, 0).contiguous(),
            b_ref.movedim(-2, 0).contiguous(),
            s0_ref.contiguous(),
        ).movedim(0, -2)
        g_got = torch.autograd.grad((got * w).sum(), [a_base, b_base, s_base])
        ga_r, gb_r, gs0_r = torch.autograd.grad(
            (want_grad_out * w).sum(), [a_ref, b_ref, s0_ref]
        )
        # Compare gradients on the active strided slices
        torch.testing.assert_close(
            g_got[0][::2, 1::2, ::2].transpose(0, 1), ga_r, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            g_got[1][::2, ::2, 1::2].transpose(0, 1), gb_r, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            g_got[2][::2, ::2].transpose(0, 1), gs0_r, rtol=1e-5, atol=1e-5
        )

    def test_torch_compile_fullgraph_zero_graph_breaks(self):
        if not _triton_available():
            pytest.skip("Triton not available")
        dev = torch.device("cuda")
        torch.manual_seed(31)

        def _fn(a: torch.Tensor, b: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
            return linear_scan(a, b, s0)

        compiled = torch.compile(_fn, fullgraph=True)
        a = (
            torch.sigmoid(torch.randn(2, 8, 64, device=dev, dtype=torch.float32))
            .detach()
            .requires_grad_(True)
        )
        b = torch.randn(2, 8, 64, device=dev, dtype=torch.float32, requires_grad=True)
        s0 = torch.randn(2, 64, device=dev, dtype=torch.float32, requires_grad=True)

        explanation = torch._dynamo.explain(_fn)(a, b, s0)
        assert explanation.graph_count == 1
        assert explanation.break_reasons == []

        out = compiled(a, b, s0)
        want = linear_scan(a, b, s0)
        torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-5)
        g_got = torch.autograd.grad(out.sum(), [a, b, s0])
        g_want = torch.autograd.grad(want.sum(), [a, b, s0])
        for gg, gw in zip(g_got, g_want, strict=True):
            torch.testing.assert_close(gg, gw, rtol=1e-5, atol=1e-5)
