"""Exogenous 2-D action-space traversal policies on ``[-1, 1]^2``.

Every policy implements ``ActionPolicy`` (``reset(gen)`` and ``step(gen) -> (x, y)``)
and produces deterministic, bounded coordinates given an explicit ``torch.Generator``.
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

__all__ = [
    "POLICY_NAMES",
    "ActionPolicy",
    "CorrelatedWalkPolicy",
    "FixationSaccadePolicy",
    "InhibitionOfReturnPolicy",
    "LevyFlightPolicy",
    "R2QuasiRandomPolicy",
    "RandomWalkPolicy",
    "RoombaPolicy",
    "UniformPolicy",
    "make_policy",
    "rollout",
]

POLICY_NAMES: tuple[str, ...] = (
    "uniform",
    "r2",
    "random_walk",
    "roomba",
    "correlated_walk",
    "fixation_saccade",
    "levy",
    "ior",
)

# Plastic constant phi_2 (real root of x^3 = x + 1) for the 2-D golden-ratio R2 sequence.
_PHI2 = 1.324717957244746
_R2_ALPHA_X = 1.0 / _PHI2
_R2_ALPHA_Y = 1.0 / (_PHI2 * _PHI2)


def _rand_uniform(gen: torch.Generator, low: float = 0.0, high: float = 1.0) -> float:
    u = float(torch.rand((), generator=gen, dtype=torch.float64).item())
    return low + (high - low) * u


def _randn_scalar(gen: torch.Generator) -> float:
    return float(torch.randn((), generator=gen, dtype=torch.float64).item())


def _reflect_unit(val: float) -> tuple[float, int]:
    """Reflect ``val`` into ``[-1, 1]`` and return ``(reflected, num_bounces)``."""
    bounces = 0
    while val < -1.0 or val > 1.0:
        if val > 1.0:
            val = 2.0 - val
        elif val < -1.0:
            val = -2.0 - val
        bounces += 1
    return val, bounces


class ActionPolicy(Protocol):
    """Stateful exogenous policy producing normalized gaze coordinates in ``[-1, 1]^2``."""

    def reset(self, gen: torch.Generator) -> None:
        """Reset internal trajectory state using ``gen``."""
        ...

    def step(self, gen: torch.Generator) -> tuple[float, float]:
        """Advance one step and return ``(x, y)`` in ``[-1, 1]^2``."""
        ...


class UniformPolicy:
    """Independent uniform sampling on ``[-1, 1]^2``."""

    def reset(self, gen: torch.Generator) -> None:
        del gen

    def step(self, gen: torch.Generator) -> tuple[float, float]:
        return _rand_uniform(gen, -1.0, 1.0), _rand_uniform(gen, -1.0, 1.0)


class R2QuasiRandomPolicy:
    """Randomized 2-D golden-ratio low-discrepancy (R2) sequence."""

    def __init__(self) -> None:
        self._ux = 0.5
        self._uy = 0.5
        self._step = 0

    def reset(self, gen: torch.Generator) -> None:
        self._ux = _rand_uniform(gen, 0.0, 1.0)
        self._uy = _rand_uniform(gen, 0.0, 1.0)
        self._step = 0

    def step(self, gen: torch.Generator) -> tuple[float, float]:
        del gen
        self._step += 1
        ux = (self._ux + self._step * _R2_ALPHA_X) % 1.0
        uy = (self._uy + self._step * _R2_ALPHA_Y) % 1.0
        return 2.0 * ux - 1.0, 2.0 * uy - 1.0


class RandomWalkPolicy:
    """Reflecting Ornstein-Uhlenbeck random walk: ``a_t = (1 - kappa) a_{t-1} + sigma eps``."""

    def __init__(self, *, sigma: float = 0.22, kappa: float = 0.05) -> None:
        if sigma < 0.0 or not (0.0 <= kappa <= 1.0):
            raise ValueError(
                f"sigma >= 0 and 0 <= kappa <= 1 required, got sigma={sigma}, kappa={kappa}"
            )
        self._sigma = float(sigma)
        self._kappa = float(kappa)
        self._x = 0.0
        self._y = 0.0
        self._has_started = False

    def reset(self, gen: torch.Generator) -> None:
        self._x = _rand_uniform(gen, -1.0, 1.0)
        self._y = _rand_uniform(gen, -1.0, 1.0)
        self._has_started = False

    def step(self, gen: torch.Generator) -> tuple[float, float]:
        if not self._has_started:
            self._has_started = True
            return self._x, self._y
        nx = (1.0 - self._kappa) * self._x + self._sigma * _randn_scalar(gen)
        ny = (1.0 - self._kappa) * self._y + self._sigma * _randn_scalar(gen)
        self._x, _ = _reflect_unit(nx)
        self._y, _ = _reflect_unit(ny)
        return self._x, self._y


class RoombaPolicy:
    """Constant-speed straight motion with wall reflection and jittered turns."""

    def __init__(
        self,
        *,
        speed: float = 0.22,
        bounce_jitter: float = 0.25,
        turn_prob: float = 0.05,
    ) -> None:
        if speed <= 0.0 or bounce_jitter < 0.0 or not (0.0 <= turn_prob <= 1.0):
            raise ValueError(
                "invalid RoombaPolicy parameters: "
                f"speed={speed}, bounce_jitter={bounce_jitter}, turn_prob={turn_prob}"
            )
        self._speed = float(speed)
        self._bounce_jitter = float(bounce_jitter)
        self._turn_prob = float(turn_prob)
        self._x = 0.0
        self._y = 0.0
        self._angle = 0.0
        self._has_started = False

    def reset(self, gen: torch.Generator) -> None:
        self._x = _rand_uniform(gen, -1.0, 1.0)
        self._y = _rand_uniform(gen, -1.0, 1.0)
        self._angle = _rand_uniform(gen, 0.0, 2.0 * math.pi)
        self._has_started = False

    def step(self, gen: torch.Generator) -> tuple[float, float]:
        if not self._has_started:
            self._has_started = True
            return self._x, self._y
        if self._turn_prob > 0.0 and _rand_uniform(gen) < self._turn_prob:
            self._angle = _rand_uniform(gen, 0.0, 2.0 * math.pi)

        vx = self._speed * math.cos(self._angle)
        vy = self._speed * math.sin(self._angle)
        self._x, bx = _reflect_unit(self._x + vx)
        self._y, by = _reflect_unit(self._y + vy)
        if bx % 2 == 1:
            vx = -vx
        if by % 2 == 1:
            vy = -vy
        if bx > 0 or by > 0:
            self._angle = math.atan2(vy, vx) + self._bounce_jitter * _randn_scalar(gen)
        return self._x, self._y


class CorrelatedWalkPolicy:
    """Smooth constant-speed foraging walk whose heading angle follows a random walk."""

    def __init__(self, *, speed: float = 0.20, angle_std: float = 0.45) -> None:
        if speed <= 0.0 or angle_std < 0.0:
            raise ValueError(
                f"speed > 0 and angle_std >= 0 required, got speed={speed}, angle_std={angle_std}"
            )
        self._speed = float(speed)
        self._angle_std = float(angle_std)
        self._x = 0.0
        self._y = 0.0
        self._angle = 0.0
        self._has_started = False

    def reset(self, gen: torch.Generator) -> None:
        self._x = _rand_uniform(gen, -1.0, 1.0)
        self._y = _rand_uniform(gen, -1.0, 1.0)
        self._angle = _rand_uniform(gen, 0.0, 2.0 * math.pi)
        self._has_started = False

    def step(self, gen: torch.Generator) -> tuple[float, float]:
        if not self._has_started:
            self._has_started = True
            return self._x, self._y
        self._angle += self._angle_std * _randn_scalar(gen)
        vx = self._speed * math.cos(self._angle)
        vy = self._speed * math.sin(self._angle)
        self._x, bx = _reflect_unit(self._x + vx)
        self._y, by = _reflect_unit(self._y + vy)
        if bx % 2 == 1:
            vx = -vx
        if by % 2 == 1:
            vy = -vy
        if bx > 0 or by > 0:
            self._angle = math.atan2(vy, vx)
        return self._x, self._y


class FixationSaccadePolicy:
    """Biologically inspired fixation (micro-saccade) + ballistic saccade jump."""

    def __init__(
        self,
        *,
        saccade_prob: float = 0.25,
        micro_std: float = 0.025,
    ) -> None:
        if not (0.0 <= saccade_prob <= 1.0) or micro_std < 0.0:
            raise ValueError(
                "0 <= saccade_prob <= 1 and micro_std >= 0 required, "
                f"got saccade_prob={saccade_prob}, micro_std={micro_std}"
            )
        self._saccade_prob = float(saccade_prob)
        self._micro_std = float(micro_std)
        self._x = 0.0
        self._y = 0.0
        self._has_started = False

    def reset(self, gen: torch.Generator) -> None:
        self._x = _rand_uniform(gen, -1.0, 1.0)
        self._y = _rand_uniform(gen, -1.0, 1.0)
        self._has_started = False

    def step(self, gen: torch.Generator) -> tuple[float, float]:
        if not self._has_started:
            self._has_started = True
            return self._x, self._y
        if _rand_uniform(gen) < self._saccade_prob:
            self._x = _rand_uniform(gen, -1.0, 1.0)
            self._y = _rand_uniform(gen, -1.0, 1.0)
        else:
            nx = self._x + self._micro_std * _randn_scalar(gen)
            ny = self._y + self._micro_std * _randn_scalar(gen)
            self._x, _ = _reflect_unit(nx)
            self._y, _ = _reflect_unit(ny)
        return self._x, self._y


class LevyFlightPolicy:
    """Power-law (truncated Pareto) jump lengths with uniform direction and reflection."""

    def __init__(
        self,
        *,
        mu: float = 1.8,
        min_step: float = 0.04,
        max_step: float = 1.8,
    ) -> None:
        if mu <= 1.0 or min_step <= 0.0 or max_step <= min_step:
            raise ValueError(
                "mu > 1 and 0 < min_step < max_step required, "
                f"got mu={mu}, min_step={min_step}, max_step={max_step}"
            )
        self._alpha = float(mu - 1.0)
        self._min_step = float(min_step)
        self._max_step = float(max_step)
        self._x = 0.0
        self._y = 0.0
        self._has_started = False

    def reset(self, gen: torch.Generator) -> None:
        self._x = _rand_uniform(gen, -1.0, 1.0)
        self._y = _rand_uniform(gen, -1.0, 1.0)
        self._has_started = False

    def step(self, gen: torch.Generator) -> tuple[float, float]:
        if not self._has_started:
            self._has_started = True
            return self._x, self._y
        # Inverse-CDF sample of truncated Pareto density p(r) ~ r^(-mu) on [r_min, r_max].
        u = _rand_uniform(gen, 0.0, 1.0)
        a = self._alpha
        low_p = self._min_step ** (-a)
        high_p = self._max_step ** (-a)
        dist = (low_p + u * (high_p - low_p)) ** (-1.0 / a)
        angle = _rand_uniform(gen, 0.0, 2.0 * math.pi)
        self._x, _ = _reflect_unit(self._x + dist * math.cos(angle))
        self._y, _ = _reflect_unit(self._y + dist * math.sin(angle))
        return self._x, self._y


class InhibitionOfReturnPolicy:
    """Saccades with Gaussian inhibition of return (IOR) over recent fixations."""

    def __init__(
        self,
        *,
        memory: int = 24,
        n_candidates: int = 32,
        sigma: float = 0.35,
        temperature: float = 0.25,
    ) -> None:
        if memory < 1 or n_candidates < 1 or sigma <= 0.0 or temperature <= 0.0:
            raise ValueError(
                "invalid IOR parameters: "
                f"memory={memory}, n_candidates={n_candidates}, "
                f"sigma={sigma}, temperature={temperature}"
            )
        self._memory = memory
        self._n_candidates = n_candidates
        self._inv_two_sigma2 = 0.5 / (sigma * sigma)
        self._temperature = float(temperature)
        self._history: deque[tuple[float, float]] = deque(maxlen=memory)

    def reset(self, gen: torch.Generator) -> None:
        del gen
        self._history.clear()

    def step(self, gen: torch.Generator) -> tuple[float, float]:
        if not self._history:
            pt = (_rand_uniform(gen, -1.0, 1.0), _rand_uniform(gen, -1.0, 1.0))
            self._history.append(pt)
            return pt

        cands = (
            torch.rand((self._n_candidates, 2), generator=gen, dtype=torch.float64)
            * 2.0
            - 1.0
        )
        hist = torch.tensor(list(self._history), dtype=torch.float64)  # (M, 2)
        diff = cands.unsqueeze(1) - hist.unsqueeze(0)  # (C, M, 2)
        dist2 = (diff * diff).sum(dim=-1)  # (C, M)
        # Stronger inhibition for more recent visits via exponential recency weights.
        recency = torch.linspace(0.5, 1.0, hist.shape[0], dtype=torch.float64)
        penalty = (torch.exp(-dist2 * self._inv_two_sigma2) * recency).sum(dim=-1)
        logits = -penalty / self._temperature
        probs = torch.softmax(logits, dim=0)
        idx = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
        pt = (float(cands[idx, 0].item()), float(cands[idx, 1].item()))
        self._history.append(pt)
        return pt


@dataclass(frozen=True)
class _PolicyMeta:
    label: str
    color: str
    category: str
    description: str


POLICY_META: dict[str, _PolicyMeta] = {
    "uniform": _PolicyMeta(
        label="一様ランダム",
        color="#64748b",
        category="跳躍・基準",
        description="毎ステップ [-1, 1]^2 から独立一様サンプル。大域完備性の基準線。",
    ),
    "r2": _PolicyMeta(
        label="準乱数 R2 列",
        color="#0284c7",
        category="低食い違い",
        description="2D 黄金比 R2 列（初期位相ランダム化）。偶然の偏りを排したカバレッジ上限。",
    ),
    "random_walk": _PolicyMeta(
        label="OU ランダムウォーク",
        color="#d97706",
        category="連続・拡散",
        description="弱い中心復元力つき反射ランダムウォーク。局所重複が大きいが拡散は遅い。",
    ),
    "roomba": _PolicyMeta(
        label="ルンバ走行",
        color="#dc2626",
        category="連続・直進",
        description="等速直進＋壁反射（微小角度ジッター）＋低確率ランダム転回。",
    ),
    "correlated_walk": _PolicyMeta(
        label="持続ランダムウォーク",
        color="#ea580c",
        category="連続・曲線",
        description="等速で進行角がランダムウォークする滑らかな曲線探索。",
    ),
    "fixation_saccade": _PolicyMeta(
        label="停留＋サッカード",
        color="#059669",
        category="眼球運動",
        description="平均 4 ステップの停留（微小ジッター）＋大跳躍。動画の時間/空間分離の本命。",
    ),
    "levy": _PolicyMeta(
        label="レヴィフライト",
        color="#7c3aed",
        category="マルチスケール",
        description="べき乗則の跳躍長分布（μ=1.8）。局所探索と画面横断ジャンプを自然に両立。",
    ),
    "ior": _PolicyMeta(
        label="復帰抑制 (IOR)",
        color="#db2777",
        category="自己回避",
        description="直近 24 ステップの訪問領域をガウス反発で避け、未訪問領域を優先探索。",
    ),
}


def make_policy(name: str) -> ActionPolicy:
    """Instantiate a default-configured policy by registered name."""
    match name:
        case "uniform":
            return UniformPolicy()
        case "r2":
            return R2QuasiRandomPolicy()
        case "random_walk":
            return RandomWalkPolicy()
        case "roomba":
            return RoombaPolicy()
        case "correlated_walk":
            return CorrelatedWalkPolicy()
        case "fixation_saccade":
            return FixationSaccadePolicy()
        case "levy":
            return LevyFlightPolicy()
        case "ior":
            return InhibitionOfReturnPolicy()
        case _:
            raise ValueError(f"unknown policy {name!r}; expected one of {POLICY_NAMES}")


def rollout(policy: ActionPolicy, steps: int, gen: torch.Generator) -> Tensor:
    """Reset ``policy`` and roll out ``steps`` actions into a ``(steps, 2)`` float64 tensor."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    policy.reset(gen)
    coords = [policy.step(gen) for _ in range(steps)]
    return torch.tensor(coords, dtype=torch.float64)
