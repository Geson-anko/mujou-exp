"""Oracle tests for exp.saccade.fovea (focus-resize mathematical parity)."""

import math

import pytest
import torch
from torch import Tensor

from exp.saccade.fovea import (
    _RADIAL_CACHE_SIZE,
    ExponentialFoveation,
    _cached_radial_offsets,
    _radial_offsets,
    action_to_focus,
    build_sampling_grid,
    focus_resize,
    focus_resize_multi,
    focus_resize_variable,
    solve_decay_rate_batch,
)


def _reference_bilinear_sample(
    image: Tensor, sample_x: Tensor, sample_y: Tensor
) -> Tensor:
    """Naive float64 reference matching focus-resize/src/sampling.rs.

    Args:
        image: ``(C, H, W)`` float64 tensor.
        sample_x: ``(out_h, out_w)`` float64 x coordinates.
        sample_y: ``(out_h, out_w)`` float64 y coordinates.
    """
    c, h, w = image.shape
    out_h, out_w = sample_x.shape
    out = torch.zeros((c, out_h, out_w), dtype=torch.float64)

    def tap(ix: int, iy: int) -> Tensor:
        if 0 <= ix < w and 0 <= iy < h:
            return image[:, iy, ix]
        return torch.zeros(c, dtype=torch.float64)

    for row in range(out_h):
        for col in range(out_w):
            sx = float(sample_x[row, col].item())
            sy = float(sample_y[row, col].item())
            x0 = math.floor(sx)
            y0 = math.floor(sy)
            fx = sx - x0
            fy = sy - y0
            top = tap(x0, y0) * (1.0 - fx) + tap(x0 + 1, y0) * fx
            bot = tap(x0, y0 + 1) * (1.0 - fx) + tap(x0 + 1, y0 + 1) * fx
            out[:, row, col] = top * (1.0 - fy) + bot * fy
    return out


class TestExponentialFoveation:
    def test_filling_boundary_and_round_trip(self):
        r, R, rho_out = 28.0, 480.0, math.hypot(63.5, 63.5)
        fov = ExponentialFoveation.filling(r, R, rho_out)

        # Forward map maps cutoff R to target half-diagonal rho_out.
        out_at_R = fov.to_out_radius(torch.tensor(R, dtype=torch.float64))
        assert abs(out_at_R.item() - rho_out) < 1e-12

        # Round-trip f(G(d)) == d across [0, R].
        d = torch.linspace(0.0, R, 200, dtype=torch.float64)
        rho = fov.to_out_radius(d)
        d_back = fov.to_source_distance(rho)
        assert torch.allclose(d_back, d, atol=1e-10, rtol=1e-10)

        # Round-trip G(f(rho)) == rho across [0, rho_out].
        rho_grid = torch.linspace(0.0, rho_out, 200, dtype=torch.float64)
        rho_back = fov.to_out_radius(fov.to_source_distance(rho_grid))
        assert torch.allclose(rho_back, rho_grid, atol=1e-10, rtol=1e-10)

    def test_local_resolution_matches_finite_difference_and_c1_seam(self):
        r, R, rho_out = 20.0, 300.0, 90.0
        fov = ExponentialFoveation.filling(r, R, rho_out)

        # Inside retention disk: exact 1:1 identity and resolution 1.
        d_in = torch.linspace(0.0, r, 25, dtype=torch.float64)
        assert torch.allclose(fov.to_out_radius(d_in), d_in, atol=1e-14)
        assert torch.allclose(
            fov.local_resolution(d_in), torch.ones_like(d_in), atol=1e-14
        )

        # C1 continuity at d = r (right derivative == 1.0).
        eps = 1e-7
        d_r = torch.tensor([r, r + eps], dtype=torch.float64)
        rho_r = fov.to_out_radius(d_r)
        right_deriv = (rho_r[1] - rho_r[0]) / eps
        assert abs(right_deriv.item() - 1.0) < 1e-6

        # Analytical d(rho)/dd matches central finite difference on (r, R).
        d_mid = torch.linspace(r + 1.0, R - 1.0, 50, dtype=torch.float64)
        fd = (fov.to_out_radius(d_mid + eps) - fov.to_out_radius(d_mid - eps)) / (
            2.0 * eps
        )
        ana = fov.local_resolution(d_mid)
        assert torch.allclose(ana, fd, atol=1e-7, rtol=1e-7)

        # Beyond cutoff R: zero resolution.
        d_out = torch.tensor([R + 1e-3, R + 100.0], dtype=torch.float64)
        assert torch.allclose(
            fov.local_resolution(d_out), torch.zeros_like(d_out), atol=0.0
        )

    def test_720p_div2k_filling_roundtrip_under_1e10(self):
        r, R, rho_out = 32.0, 720.0, math.hypot(63.5, 63.5)
        fov = ExponentialFoveation.filling(r, R, rho_out)

        out_at_R = fov.to_out_radius(torch.tensor(R, dtype=torch.float64))
        assert abs(out_at_R.item() - rho_out) < 1e-12

        d = torch.linspace(0.0, R, 300, dtype=torch.float64)
        d_back = fov.to_source_distance(fov.to_out_radius(d))
        assert torch.allclose(d_back, d, atol=1e-10, rtol=1e-10)

    @pytest.mark.parametrize(
        ("r", "R", "target"),
        [
            (90.0, 480.0, 90.0),  # r == target
            (100.0, 480.0, 90.0),  # r > target
            (20.0, 80.0, 90.0),  # target > R
            (-1.0, 480.0, 90.0),  # negative r
            (float("nan"), 480.0, 90.0),
            (20.0, float("inf"), 90.0),
        ],
    )
    def test_filling_invalid_preconditions_raise(
        self, r: float, R: float, target: float
    ):
        with pytest.raises(ValueError, match="retention_radius"):
            ExponentialFoveation.filling(r, R, target)

    @pytest.mark.parametrize(
        ("r", "R", "beta"),
        [
            (30.0, 30.0, 0.01),
            (40.0, 30.0, 0.01),
            (10.0, 50.0, 0.0),
            (10.0, 50.0, -0.02),
            (-1.0, 50.0, 0.01),
        ],
    )
    def test_spotlight_invalid_preconditions_raise(
        self, r: float, R: float, beta: float
    ):
        with pytest.raises(ValueError):
            ExponentialFoveation.spotlight(r, R, beta)


class TestFocusResize:
    def test_action_to_focus_corners_and_center(self):
        actions = torch.tensor(
            [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]], dtype=torch.float64
        )
        focus = action_to_focus(actions, src_size=(854, 480))
        expected = torch.tensor(
            [[0.0, 0.0], [426.5, 239.5], [853.0, 479.0]], dtype=torch.float64
        )
        assert torch.allclose(focus, expected, atol=1e-12)

    @pytest.mark.parametrize("decay_rate", [None, 0.05])
    def test_matches_reference_bilinear_sampler_float64(self, decay_rate: float | None):
        gen = torch.Generator().manual_seed(42)
        images = torch.rand((2, 3, 24, 32), generator=gen, dtype=torch.float64)
        # Include an interior focus and an edge focus that triggers zero padding.
        focus = torch.tensor([[14.3, 11.7], [1.2, 22.8]], dtype=torch.float64)
        r, R, out_size = 3.0, 20.0, (12, 12)

        actual = focus_resize(
            images,
            focus,
            retention_radius=r,
            cutoff_radius=R,
            out_size=out_size,
            decay_rate=decay_rate,
        )
        out_half_diag = math.hypot((out_size[0] - 1) / 2.0, (out_size[1] - 1) / 2.0)
        fov = (
            ExponentialFoveation.filling(r, R, out_half_diag)
            if decay_rate is None
            else ExponentialFoveation.spotlight(r, R, decay_rate)
        )
        sx, sy, kept = build_sampling_grid(focus, fov, out_size)

        for b in range(images.shape[0]):
            ref = _reference_bilinear_sample(images[b], sx[b], sy[b])
            ref = ref * kept[b].to(ref.dtype).unsqueeze(0)
            assert torch.allclose(actual[b], ref, atol=1e-12, rtol=1e-12)

    def test_retention_disk_preserves_pixels_1to1(self):
        gen = torch.Generator().manual_seed(7)
        images = torch.rand((1, 3, 33, 33), generator=gen, dtype=torch.float64)
        focus = torch.tensor([[16.0, 16.0]], dtype=torch.float64)
        out = focus_resize(
            images,
            focus,
            retention_radius=4.5,
            cutoff_radius=20.0,
            out_size=(15, 15),
        )
        # Output center is (7, 7); 7x7 square around it has max radius hypot(3, 3) = 4.24 <= 4.5.
        assert torch.allclose(
            out[0, :, 4:11, 4:11], images[0, :, 13:20, 13:20], atol=1e-12
        )

    def test_720p_action_to_focus_and_central_disk_preservation(self):
        actions = torch.tensor(
            [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]], dtype=torch.float64
        )
        focus = action_to_focus(actions, src_size=(1280, 720))
        expected = torch.tensor(
            [[0.0, 0.0], [639.5, 359.5], [1279.0, 719.0]], dtype=torch.float64
        )
        assert torch.allclose(focus, expected, atol=1e-12)

        gen = torch.Generator().manual_seed(17)
        images = torch.rand((1, 3, 720, 1280), generator=gen, dtype=torch.float64)
        center_focus = focus[1:2]
        out = focus_resize(
            images,
            center_focus,
            retention_radius=32.0,
            cutoff_radius=720.0,
            out_size=(128, 128),
        )
        assert out.shape == (1, 3, 128, 128)
        assert torch.isfinite(out).all()
        # Compare 1:1 central disk pixels (|dx|, |dy| <= 22.5 -> radius <= 31.82 <= 32.0)
        # against bilinear reference at exact half-pixel center (639.5, 359.5).
        out_half_diag = math.hypot(63.5, 63.5)
        fov = ExponentialFoveation.filling(32.0, 720.0, out_half_diag)
        sx, sy, _ = build_sampling_grid(center_focus, fov, (128, 128))
        # Slice a central patch [42:86, 42:86] (44x44 around center 63.5)
        sub_ref = _reference_bilinear_sample(
            images[0], sx[0, 42:86, 42:86], sy[0, 42:86, 42:86]
        )
        assert torch.allclose(out[0, :, 42:86, 42:86], sub_ref, atol=1e-12, rtol=1e-12)

    def test_focus_gradient_is_finite_and_nonzero(self):
        gen = torch.Generator().manual_seed(3)
        images = torch.rand((1, 3, 20, 24), generator=gen, dtype=torch.float64)
        focus = torch.tensor([[10.5, 9.5]], dtype=torch.float64, requires_grad=True)
        out = focus_resize(
            images,
            focus,
            retention_radius=2.5,
            cutoff_radius=15.0,
            out_size=(10, 10),
        )
        out.sum().backward()
        assert focus.grad is not None
        assert torch.isfinite(focus.grad).all()
        assert focus.grad.abs().sum().item() > 0.0


class TestFocusResizeMulti:
    @pytest.mark.parametrize("decay_rate", [None, 0.05])
    @pytest.mark.parametrize("num_glimpses", [1, 5])
    def test_matches_stacked_focus_resize_float64_and_uint8(
        self, decay_rate: float | None, num_glimpses: int
    ):
        gen = torch.Generator().manual_seed(123)
        batch, channels, height, width = 3, 3, 24, 32
        out_size = (14, 10)  # non-square (out_w, out_h) catches axis swaps
        images = (
            torch.rand(
                (batch, channels, height, width), generator=gen, dtype=torch.float64
            )
            * 255.0
        )
        # Mix interior, near-border, and out-of-bounds focus coordinates.
        focus = torch.stack(
            [
                torch.rand((batch, num_glimpses), generator=gen, dtype=torch.float64)
                * (width + 4.0)
                - 2.0,
                torch.rand((batch, num_glimpses), generator=gen, dtype=torch.float64)
                * (height + 4.0)
                - 2.0,
            ],
            dim=-1,
        )
        r, R = 3.0, 20.0

        actual = focus_resize_multi(
            images,
            focus,
            retention_radius=r,
            cutoff_radius=R,
            out_size=out_size,
            decay_rate=decay_rate,
        )
        assert actual.shape == (batch, num_glimpses, channels, out_size[1], out_size[0])

        stacked_ref = torch.stack(
            [
                focus_resize(
                    images,
                    focus[:, k],
                    retention_radius=r,
                    cutoff_radius=R,
                    out_size=out_size,
                    decay_rate=decay_rate,
                )
                for k in range(num_glimpses)
            ],
            dim=1,
        )

        max_diff = (actual - stacked_ref).abs().max().item()
        assert max_diff < 1e-12

        actual_u8 = actual.clamp(0.0, 255.0).round().to(torch.uint8)
        ref_u8 = stacked_ref.clamp(0.0, 255.0).round().to(torch.uint8)
        assert torch.equal(actual_u8, ref_u8)

    @pytest.mark.parametrize("decay_rate", [None, 0.05])
    def test_gradients_match_stacked_focus_resize(self, decay_rate: float | None):
        gen = torch.Generator().manual_seed(77)
        batch, num_glimpses = 3, 4
        out_size = (12, 10)
        base_images = torch.rand((batch, 3, 22, 28), generator=gen, dtype=torch.float64)
        base_focus = torch.stack(
            [
                torch.rand((batch, num_glimpses), generator=gen, dtype=torch.float64)
                * 24.0
                + 2.0,
                torch.rand((batch, num_glimpses), generator=gen, dtype=torch.float64)
                * 18.0
                + 2.0,
            ],
            dim=-1,
        )
        weights = torch.randn(
            (batch, num_glimpses, 3, out_size[1], out_size[0]),
            generator=gen,
            dtype=torch.float64,
        )

        images_multi = base_images.clone().requires_grad_(True)
        focus_multi = base_focus.clone().requires_grad_(True)
        out_multi = focus_resize_multi(
            images_multi,
            focus_multi,
            retention_radius=2.5,
            cutoff_radius=16.0,
            out_size=out_size,
            decay_rate=decay_rate,
        )
        (out_multi * weights).sum().backward()

        images_ref = base_images.clone().requires_grad_(True)
        focus_ref = base_focus.clone().requires_grad_(True)
        out_ref = torch.stack(
            [
                focus_resize(
                    images_ref,
                    focus_ref[:, k],
                    retention_radius=2.5,
                    cutoff_radius=16.0,
                    out_size=out_size,
                    decay_rate=decay_rate,
                )
                for k in range(num_glimpses)
            ],
            dim=1,
        )
        (out_ref * weights).sum().backward()

        assert images_multi.grad is not None and images_ref.grad is not None
        assert focus_multi.grad is not None and focus_ref.grad is not None
        assert torch.isfinite(images_multi.grad).all()
        assert torch.isfinite(focus_multi.grad).all()
        assert images_multi.grad.abs().sum().item() > 0.0
        assert focus_multi.grad.abs().sum().item() > 0.0
        assert (images_multi.grad - images_ref.grad).abs().max().item() < 1e-12
        assert (focus_multi.grad - focus_ref.grad).abs().max().item() < 1e-12

    @pytest.mark.parametrize(
        (
            "images_shape",
            "images_dtype",
            "focus_shape",
            "focus_dtype",
            "out_size",
            "msg",
        ),
        [
            ((3, 16, 16), torch.float32, (2, 3, 2), torch.float32, (8, 8), "images"),
            ((2, 3, 16, 16), torch.uint8, (2, 3, 2), torch.float32, (8, 8), "floating"),
            ((2, 3, 16, 1), torch.float32, (2, 3, 2), torch.float32, (8, 8), "spatial"),
            ((2, 3, 1, 16), torch.float32, (2, 3, 2), torch.float32, (8, 8), "spatial"),
            ((2, 3, 16, 16), torch.float32, (2, 2), torch.float32, (8, 8), "focus"),
            ((2, 3, 16, 16), torch.float32, (3, 3, 2), torch.float32, (8, 8), "focus"),
            ((2, 3, 16, 16), torch.float32, (2, 3, 3), torch.float32, (8, 8), "focus"),
            ((2, 3, 16, 16), torch.float32, (2, 0, 2), torch.float32, (8, 8), "K >= 1"),
            ((2, 3, 16, 16), torch.float32, (2, 3, 2), torch.int64, (8, 8), "floating"),
            ((2, 3, 16, 16), torch.float32, (2, 3, 2), torch.float64, (8, 8), "dtype"),
            (
                (2, 3, 16, 16),
                torch.float32,
                (2, 3, 2),
                torch.float32,
                (1, 8),
                "out_size",
            ),
            (
                (2, 3, 16, 16),
                torch.float32,
                (2, 3, 2),
                torch.float32,
                (8, 1),
                "out_size",
            ),
        ],
    )
    def test_invalid_inputs_raise_value_error(
        self,
        images_shape: tuple[int, ...],
        images_dtype: torch.dtype,
        focus_shape: tuple[int, ...],
        focus_dtype: torch.dtype,
        out_size: tuple[int, int],
        msg: str,
    ):
        images = torch.zeros(images_shape, dtype=images_dtype)
        focus = torch.zeros(focus_shape, dtype=focus_dtype)
        with pytest.raises(ValueError) as exc:
            focus_resize_multi(
                images,
                focus,
                retention_radius=2.0,
                cutoff_radius=12.0,
                out_size=out_size,
            )
        assert msg in str(exc.value)


class TestSolveDecayRateBatch:
    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
    def test_matches_scalar_filling_across_edge_cases(self, dtype: torch.dtype):
        rho_out = math.hypot(63.5, 63.5)
        cases = [
            (0.0, rho_out + 1e-3),
            (1e-4, 200.0),
            (32.0, 720.0),
            (64.0, 1440.0),
            (rho_out - 0.1, 160.0),
            (rho_out - 1e-3, 160.0),
            (8.0, 1440.0),
            (12.0, 1200.0),
        ]
        r_t = torch.tensor([c[0] for c in cases], dtype=dtype)
        big_r_t = torch.tensor([c[1] for c in cases], dtype=dtype)

        got = solve_decay_rate_batch(r_t, big_r_t, rho_out)
        assert got.dtype == dtype
        assert got.shape == (len(cases),)

        want = torch.tensor(
            [
                ExponentialFoveation.filling(
                    float(r_t[idx].item()),
                    float(big_r_t[idx].item()),
                    rho_out,
                ).decay_rate
                for idx in range(len(cases))
            ],
            dtype=dtype,
        )
        tol = 1e-12 if dtype == torch.float64 else 1e-5
        torch.testing.assert_close(got, want, rtol=tol, atol=tol)

    def test_broadcasting_and_dtype_promotion(self):
        rho_out = math.hypot(15.5, 11.5)
        r = torch.tensor([[2.0], [5.0]], dtype=torch.float32)  # (2, 1)
        big_r = torch.tensor([[30.0, 80.0, 200.0]], dtype=torch.float64)  # (1, 3)

        got = solve_decay_rate_batch(r, big_r, rho_out)
        assert got.shape == (2, 3)
        assert got.dtype == torch.float64
        for i in range(2):
            for j in range(3):
                want = ExponentialFoveation.filling(
                    float(r[i, 0].item()), float(big_r[0, j].item()), rho_out
                ).decay_rate
                assert abs(float(got[i, j].item()) - want) < 1e-12

    @pytest.mark.parametrize(
        ("r_vals", "big_r_vals", "rho_out"),
        [
            ([-0.1], [200.0], 90.0),
            ([90.0], [200.0], 90.0),
            ([95.0], [200.0], 90.0),
            ([10.0], [90.0], 90.0),
            ([10.0], [85.0], 90.0),
            ([float("nan")], [200.0], 90.0),
            ([10.0], [float("inf")], 90.0),
            ([10.0], [200.0], 0.0),
            ([10.0], [200.0], float("nan")),
        ],
    )
    def test_invalid_domain_raises_value_error(
        self, r_vals: list[float], big_r_vals: list[float], rho_out: float
    ):
        r = torch.tensor(r_vals, dtype=torch.float64)
        big_r = torch.tensor(big_r_vals, dtype=torch.float64)
        with pytest.raises(ValueError):
            solve_decay_rate_batch(r, big_r, rho_out)


class TestFocusResizeVariable:
    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
    @pytest.mark.parametrize(
        "shape_mode", ["scalar", "batch_1d", "batch_col", "full_bk"]
    )
    def test_matches_per_glimpse_focus_resize_and_broadcasting(
        self, dtype: torch.dtype, shape_mode: str
    ):
        gen = torch.Generator().manual_seed(303)
        batch, channels, height, width = 3, 3, 28, 36
        num_glimpses = 4
        out_size = (14, 10)  # non-square out_size
        images = torch.rand(
            (batch, channels, height, width), generator=gen, dtype=dtype
        )
        focus = torch.stack(
            [
                torch.rand((batch, num_glimpses), generator=gen, dtype=dtype)
                * (width + 2.0)
                - 1.0,
                torch.rand((batch, num_glimpses), generator=gen, dtype=dtype)
                * (height + 2.0)
                - 1.0,
            ],
            dim=-1,
        )

        if shape_mode == "scalar":
            r = torch.tensor(2.5, dtype=dtype)
            big_r = torch.tensor(24.0, dtype=dtype)
        elif shape_mode == "batch_1d":
            r = torch.tensor([1.0, 3.0, 5.0], dtype=dtype)
            big_r = torch.tensor([18.0, 26.0, 40.0], dtype=dtype)
        elif shape_mode == "batch_col":
            r = torch.tensor([[1.5], [2.5], [4.5]], dtype=dtype)
            big_r = torch.tensor([[16.0], [22.0], [35.0]], dtype=dtype)
        else:
            r = (
                1.0
                + torch.rand((batch, num_glimpses), generator=gen, dtype=dtype) * 4.0
            )
            big_r = (
                15.0
                + torch.rand((batch, num_glimpses), generator=gen, dtype=dtype) * 30.0
            )

        actual = focus_resize_variable(images, focus, r, big_r, out_size)
        assert actual.shape == (batch, num_glimpses, channels, out_size[1], out_size[0])
        assert actual.dtype == dtype

        r_bk = torch.broadcast_to(
            r.unsqueeze(1) if r.ndim == 1 else r, (batch, num_glimpses)
        )
        big_r_bk = torch.broadcast_to(
            big_r.unsqueeze(1) if big_r.ndim == 1 else big_r, (batch, num_glimpses)
        )
        stacked_ref = torch.stack(
            [
                torch.stack(
                    [
                        focus_resize(
                            images[b : b + 1],
                            focus[b : b + 1, k],
                            retention_radius=float(r_bk[b, k].item()),
                            cutoff_radius=float(big_r_bk[b, k].item()),
                            out_size=out_size,
                        )[0]
                        for k in range(num_glimpses)
                    ],
                    dim=0,
                )
                for b in range(batch)
            ],
            dim=0,
        )

        tol = 1e-12 if dtype == torch.float64 else 1e-5
        torch.testing.assert_close(actual, stacked_ref, rtol=tol, atol=tol)

    def test_gradients_match_per_glimpse_focus_resize(self):
        gen = torch.Generator().manual_seed(404)
        batch, num_glimpses = 2, 3
        out_size = (12, 10)
        base_images = torch.rand((batch, 3, 24, 30), generator=gen, dtype=torch.float64)
        base_focus = torch.stack(
            [
                torch.rand((batch, num_glimpses), generator=gen, dtype=torch.float64)
                * 24.0
                + 3.0,
                torch.rand((batch, num_glimpses), generator=gen, dtype=torch.float64)
                * 18.0
                + 3.0,
            ],
            dim=-1,
        )
        r = torch.tensor([[1.0, 2.5, 4.0], [0.5, 3.0, 5.0]], dtype=torch.float64)
        big_r = torch.tensor(
            [[16.0, 22.0, 30.0], [18.0, 28.0, 45.0]], dtype=torch.float64
        )
        weights = torch.randn(
            (batch, num_glimpses, 3, out_size[1], out_size[0]),
            generator=gen,
            dtype=torch.float64,
        )

        img_var = base_images.clone().requires_grad_(True)
        foc_var = base_focus.clone().requires_grad_(True)
        out_var = focus_resize_variable(img_var, foc_var, r, big_r, out_size)
        (out_var * weights).sum().backward()

        img_ref = base_images.clone().requires_grad_(True)
        foc_ref = base_focus.clone().requires_grad_(True)
        out_ref = torch.stack(
            [
                torch.stack(
                    [
                        focus_resize(
                            img_ref[b : b + 1],
                            foc_ref[b : b + 1, k],
                            retention_radius=float(r[b, k].item()),
                            cutoff_radius=float(big_r[b, k].item()),
                            out_size=out_size,
                        )[0]
                        for k in range(num_glimpses)
                    ],
                    dim=0,
                )
                for b in range(batch)
            ],
            dim=0,
        )
        (out_ref * weights).sum().backward()

        assert img_var.grad is not None and img_ref.grad is not None
        assert foc_var.grad is not None and foc_ref.grad is not None
        assert torch.isfinite(img_var.grad).all()
        assert torch.isfinite(foc_var.grad).all()
        assert img_var.grad.abs().sum().item() > 0.0
        assert foc_var.grad.abs().sum().item() > 0.0
        torch.testing.assert_close(img_var.grad, img_ref.grad, rtol=0, atol=1e-12)
        torch.testing.assert_close(foc_var.grad, foc_ref.grad, rtol=0, atol=1e-12)


class TestRadialOffsetsCache:
    def test_cache_equivalence_and_bounded_size(self):
        _cached_radial_offsets.cache_clear()
        out_size = (16, 14)
        out_half_diag = math.hypot((out_size[0] - 1) * 0.5, (out_size[1] - 1) * 0.5)

        fov0 = ExponentialFoveation.filling(2.0, 20.0, out_half_diag)
        dx1, dy1, kept1 = _radial_offsets(
            fov0, out_size, dtype=torch.float64, device=torch.device("cpu")
        )
        dx2, dy2, kept2 = _radial_offsets(
            fov0, out_size, dtype=torch.float64, device=torch.device("cpu")
        )
        assert dx1 is dx2 and dy1 is dy2 and kept1 is kept2
        assert (
            not dx1.requires_grad and not dy1.requires_grad and not kept1.requires_grad
        )
        assert _cached_radial_offsets.cache_info().hits >= 1

        # Evict past _RADIAL_CACHE_SIZE (64) and verify cache size remains bounded.
        for i in range(_RADIAL_CACHE_SIZE + 12):
            fov_i = ExponentialFoveation.filling(
                1.0 + 0.05 * i, 20.0 + 0.5 * i, out_half_diag
            )
            _radial_offsets(
                fov_i, out_size, dtype=torch.float64, device=torch.device("cpu")
            )
        info = _cached_radial_offsets.cache_info()
        assert info.maxsize == _RADIAL_CACHE_SIZE <= 64
        assert info.currsize <= _RADIAL_CACHE_SIZE
