"""Oracle tests for exp.saccade.policies (2D action-space traversal policies)."""

import math

import pytest
import torch

from exp.saccade.policies import (
    POLICY_NAMES,
    FixationSaccadePolicy,
    InhibitionOfReturnPolicy,
    LevyFlightPolicy,
    R2QuasiRandomPolicy,
    RandomWalkPolicy,
    RoombaPolicy,
    UniformPolicy,
    make_policy,
    rollout,
)


class TestPolicyContracts:
    @pytest.mark.parametrize("name", POLICY_NAMES)
    def test_bounds_finiteness_and_determinism(self, name: str):
        p1 = make_policy(name)
        t1 = rollout(p1, steps=64, gen=torch.Generator().manual_seed(123))

        assert t1.shape == (64, 2)
        assert torch.isfinite(t1).all()
        assert (t1 >= -1.0).all() and (t1 <= 1.0).all()

        # Exact replay with the same seed.
        p2 = make_policy(name)
        t2 = rollout(p2, steps=64, gen=torch.Generator().manual_seed(123))
        assert torch.equal(t1, t2)

        # Reset + same seed reproduces the same trajectory.
        t3 = rollout(p1, steps=64, gen=torch.Generator().manual_seed(123))
        assert torch.equal(t1, t3)

        # Different seed produces a different trajectory.
        t4 = rollout(p1, steps=64, gen=torch.Generator().manual_seed(999))
        assert not torch.equal(t1, t4)

    def test_unknown_policy_raises(self):
        with pytest.raises(ValueError, match="unknown policy"):
            make_policy("nonexistent_policy")


class TestPolicyBehaviorOracles:
    def test_random_walk_degenerates_to_deterministic_ou_decay(self):
        # sigma=0 turns OU into exact exponential decay a_t = (1 - kappa)^t * a_0.
        policy = RandomWalkPolicy(sigma=0.0, kappa=0.2)
        traj = rollout(policy, steps=10, gen=torch.Generator().manual_seed(0))
        a0 = traj[0]
        for t in range(10):
            expected = ((1.0 - 0.2) ** t) * a0
            assert torch.allclose(traj[t], expected, atol=1e-12)

    def test_roomba_constant_speed_in_interior(self):
        speed = 0.05
        policy = RoombaPolicy(speed=speed, bounce_jitter=0.0, turn_prob=0.0)
        traj = rollout(policy, steps=80, gen=torch.Generator().manual_seed(1))
        diffs = (traj[1:] - traj[:-1]).norm(dim=-1)
        # Steps that do not bounce off a wall move by exactly `speed`.
        interior = (traj[:-1].abs().max(dim=-1).values < 1.0 - speed) & (
            traj[1:].abs().max(dim=-1).values < 1.0 - speed
        )
        assert interior.any()
        assert torch.allclose(
            diffs[interior],
            torch.full_like(diffs[interior], speed),
            atol=1e-12,
        )

    def test_fixation_saccade_degenerates_at_extremes(self):
        # saccade_prob=0: only micro-saccades around the initial fixation.
        p_fix = FixationSaccadePolicy(saccade_prob=0.0, micro_std=0.02)
        t_fix = rollout(p_fix, steps=40, gen=torch.Generator().manual_seed(5))
        step_dists = (t_fix[1:] - t_fix[:-1]).norm(dim=-1)
        assert step_dists.max().item() < 0.15

        # saccade_prob=1: every step jumps uniformly, matching large mean step length.
        p_jump = FixationSaccadePolicy(saccade_prob=1.0, micro_std=0.02)
        t_jump = rollout(p_jump, steps=200, gen=torch.Generator().manual_seed(5))
        jump_mean = (t_jump[1:] - t_jump[:-1]).norm(dim=-1).mean().item()
        # Analytical mean distance between two uniform points on [-1, 1]^2 is ~1.0428.
        assert 0.85 < jump_mean < 1.25

    def test_r2_has_lower_grid_discrepancy_than_uniform(self):
        def grid_cv(traj: torch.Tensor, bins: int = 4) -> float:
            idx = ((traj + 1.0) * 0.5 * bins).long().clamp(0, bins - 1)
            counts = torch.bincount(idx[:, 0] * bins + idx[:, 1], minlength=bins * bins)
            f = counts.to(torch.float64)
            return float((f.std(unbiased=False) / f.mean()).item())

        r2_cvs = [
            grid_cv(
                rollout(R2QuasiRandomPolicy(), 64, torch.Generator().manual_seed(s))
            )
            for s in range(16)
        ]
        uni_cvs = [
            grid_cv(rollout(UniformPolicy(), 64, torch.Generator().manual_seed(s)))
            for s in range(16)
        ]
        assert sum(r2_cvs) / len(r2_cvs) < 0.5 * (sum(uni_cvs) / len(uni_cvs))

    def test_levy_is_heavy_tailed(self):
        traj = rollout(
            LevyFlightPolicy(mu=1.7, min_step=0.03, max_step=1.8),
            steps=500,
            gen=torch.Generator().manual_seed(11),
        )
        dists = (traj[1:] - traj[:-1]).norm(dim=-1)
        q50 = float(dists.quantile(0.50).item())
        q95 = float(dists.quantile(0.95).item())
        assert q95 / max(q50, 1e-9) > 4.0

    def test_ior_covers_more_spread_than_uniform_in_short_horizon(self):
        def min_pairwise_mean(traj: torch.Tensor) -> float:
            d = torch.cdist(traj, traj)
            d.fill_diagonal_(math.inf)
            return float(d.min(dim=-1).values.mean().item())

        ior_nn = [
            min_pairwise_mean(
                rollout(
                    InhibitionOfReturnPolicy(), 16, torch.Generator().manual_seed(s)
                )
            )
            for s in range(16)
        ]
        uni_nn = [
            min_pairwise_mean(
                rollout(UniformPolicy(), 16, torch.Generator().manual_seed(s))
            )
            for s in range(16)
        ]
        assert sum(ior_nn) / len(ior_nn) > sum(uni_nn) / len(uni_nn)
