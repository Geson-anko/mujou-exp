"""Oracle tests for exp.saccade.policy_viz (coverage metrics and HTML report)."""

import math

import torch

from exp.saccade.fovea import ExponentialFoveation
from exp.saccade.policies import POLICY_NAMES
from exp.saccade.policy_viz import (
    CoverageConfig,
    build_report_html,
    evaluate_trajectory_coverage,
)


class TestCoverageOracles:
    def test_single_center_fixation_matches_disk_area_and_is_invariant_on_repeat(self):
        cfg = CoverageConfig(
            src_size=(200, 100),
            out_size=(64, 64),
            retention_radius=16.0,
            cutoff_radius=120.0,
            eval_grid=(100, 50),
        )
        # Repeat the exact same center point 4 times.
        traj = torch.zeros((4, 2), dtype=torch.float64)
        res = evaluate_trajectory_coverage(traj, cfg)

        expected_area_frac = (math.pi * cfg.retention_radius**2) / (200.0 * 100.0)
        assert abs(res["fovea_cov"][0] - expected_area_frac) < 0.015

        # Repeated fixations must leave cumulative coverage unchanged.
        for key in ("fovea_cov", "hires_cov", "mean_res", "covering_radius"):
            vals = res[key]
            assert all(abs(v - vals[0]) < 1e-12 for v in vals)

        # Covering radius from center to corner of 200x100 frame is ~hypot(100, 50) = 111.8 px.
        assert abs(res["covering_radius"][0] - math.hypot(99.0, 49.0)) < 3.0

    def test_cumulative_metrics_are_monotonic_and_full_grid_saturates(self):
        cfg = CoverageConfig(
            src_size=(120, 80),
            out_size=(64, 64),
            retention_radius=20.0,
            cutoff_radius=100.0,
            eval_grid=(60, 40),
        )
        # Dense grid covering the entire frame with spacing <= r.
        xs = torch.linspace(-1.0, 1.0, 7, dtype=torch.float64)
        ys = torch.linspace(-1.0, 1.0, 5, dtype=torch.float64)
        gx, gy = torch.meshgrid(xs, ys, indexing="xy")
        traj = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)

        res = evaluate_trajectory_coverage(traj, cfg)
        for i in range(len(traj) - 1):
            assert res["fovea_cov"][i + 1] >= res["fovea_cov"][i] - 1e-12
            assert res["hires_cov"][i + 1] >= res["hires_cov"][i] - 1e-12
            assert res["mean_res"][i + 1] >= res["mean_res"][i] - 1e-12
            assert res["covering_radius"][i + 1] <= res["covering_radius"][i] + 1e-12

        assert res["fovea_cov"][-1] > 0.999
        assert res["mean_res"][-1] > 0.999
        assert res["covering_radius"][-1] <= cfg.retention_radius

    def test_mean_res_matches_direct_foveation_formula(self):
        cfg = CoverageConfig(
            src_size=(100, 100),
            out_size=(64, 64),
            retention_radius=12.0,
            cutoff_radius=80.0,
            eval_grid=(25, 25),
        )
        traj = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float64)
        res = evaluate_trajectory_coverage(traj, cfg)

        out_hd = math.hypot((64 - 1) / 2.0, (64 - 1) / 2.0)
        fov = ExponentialFoveation.filling(12.0, 80.0, out_hd)
        gx = torch.linspace(0.0, 99.0, 25, dtype=torch.float64)
        gy = torch.linspace(0.0, 99.0, 25, dtype=torch.float64)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        d0 = torch.hypot(xx - 24.75, yy - 24.75)
        d1 = torch.hypot(xx - 74.25, yy - 74.25)
        r_max = torch.maximum(fov.local_resolution(d0), fov.local_resolution(d1))
        assert abs(res["mean_res"][1] - r_max.mean().item()) < 1e-12


class TestReportHtml:
    def test_build_report_html_is_standalone_and_contains_all_policies(self):
        cfg = CoverageConfig(
            src_size=(200, 112),
            out_size=(64, 64),
            retention_radius=12.0,
            cutoff_radius=140.0,
            eval_grid=(32, 18),
        )
        html = build_report_html(steps=16, n_seeds=2, cfg=cfg)
        assert "<!DOCTYPE html>" in html
        assert "<canvas" in html
        for name in POLICY_NAMES:
            assert name in html
        # Standalone HTML must not depend on external CDNs.
        assert "https://cdn" not in html
        assert "http://cdn" not in html
