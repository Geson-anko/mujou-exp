"""Strict monocular causal FIFO saccade stream for static (S1/DIV2K) and video (S2).

Each step samples a single gaze action ``a_t = policy.step(policy_gen)`` and
acquires a single ``out_size`` foveated uint8 glimpse ``o_t`` from the current
``src_size`` frame via ``exp.saccade.fovea.focus_resize``.

Key invariants:
- **Zero future peek**: frames are pulled one at a time on demand; no frame
  after the current arrival index is ever accessed.
- **Zero cross-video pairing**: video cuts and loop wraps set ``reset=True``,
  flush the FIFO ring immediately, and reset the exogenous policy.
- **Chunk equivalence**: ``next_chunk(L)`` calls ``next_step()`` ``L`` times,
  guaranteeing bit-exact parity with ``L=1`` in frames, actions, glimpses,
  queries, resets, and RNG consumption order.
"""

import math
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from exp.saccade.data import (
    FRAME_DT,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    HELD_OUT_DEFAULT,
    VideoFrameSource,
    open_video_source,
    train_videos,
)
from exp.saccade.fovea import action_to_focus, focus_resize
from exp.saccade.policies import ActionPolicy, make_policy

__all__ = [
    "CUTOFF_RADIUS",
    "OUT_SIZE",
    "RETENTION_RADIUS",
    "S_MAX",
    "SRC_SIZE",
    "CausalSaccadeStream",
    "SaccadeChunk",
    "SaccadeStep",
]

SRC_SIZE: tuple[int, int] = (FRAME_WIDTH, FRAME_HEIGHT)
OUT_SIZE: tuple[int, int] = (128, 128)
RETENTION_RADIUS = 28.0
CUTOFF_RADIUS = 480.0
S_MAX = 64


@dataclass(frozen=True)
class SaccadeStep:
    """Single monocular step emitted by ``CausalSaccadeStream.next_step()``.

    Attributes:
        obs: ``(3, out_h, out_w)`` uint8 foveated glimpse ``o_t``.
        action: ``(2,)`` float32 gaze coordinate ``a_t`` in ``[-1, 1]^2``.
        reset: ``True`` at segment start (new frame in S1; video cut/wrap in S2).
        seg_id: Monotonic segment counter.
        video_idx: Index into ``stream.video_names``.
        frame_idx: Local frame index inside the current video.
        query_valid: ``False`` on step 0 of a segment (no self-copy leak).
        is_past: ``False`` for future prediction (``src = k - d, tgt = k``),
            ``True`` for past memory readout (``src = k, tgt = k - d``).
        src_offset: Steps backward from current step ``k`` to belief source ``b``.
        tgt_offset: Steps backward from current step ``k`` to target ``(a_q, E_q)``.
        delta_t: Signed scene time delta (``+d`` / ``-d`` in S2; ``0`` in S1).
        target_action: ``(2,)`` float32 query action ``a_q``.
        target_obs: ``(3, out_h, out_w)`` uint8 observed target glimpse ``o_q``.
    """

    obs: Tensor
    action: Tensor
    reset: bool
    seg_id: int
    video_idx: int
    frame_idx: int
    query_valid: bool
    is_past: bool
    src_offset: int
    tgt_offset: int
    delta_t: int
    target_action: Tensor
    target_obs: Tensor


@dataclass(frozen=True)
class SaccadeChunk:
    """Chronological chunk of ``L`` consecutive ``SaccadeStep``s.

    Tensor shapes have leading dimension ``L``: ``obs: (L, 3, out_h, out_w)``,
    ``action: (L, 2)``, ``reset: (L,)``, ``seg_id: (L,)``, ``video_idx: (L,)``,
    ``frame_idx: (L,)``, ``query_valid: (L,)``, ``is_past: (L,)``,
    ``src_offset: (L,)``, ``tgt_offset: (L,)``, ``delta_t: (L,)``,
    ``target_action: (L, 2)``, ``target_obs: (L, 3, out_h, out_w)``.
    """

    obs: Tensor
    action: Tensor
    reset: Tensor
    seg_id: Tensor
    video_idx: Tensor
    frame_idx: Tensor
    query_valid: Tensor
    is_past: Tensor
    src_offset: Tensor
    tgt_offset: Tensor
    delta_t: Tensor
    target_action: Tensor
    target_obs: Tensor


def _serialize_value(v: Any) -> Any:
    if isinstance(v, deque):
        return {"__deque__": [_serialize_value(x) for x in v], "maxlen": v.maxlen}
    if isinstance(v, list):
        return [_serialize_value(x) for x in v]
    if isinstance(v, tuple):
        return {"__tuple__": [_serialize_value(x) for x in v]}
    if isinstance(v, dict):
        return {k: _serialize_value(val) for k, val in v.items()}
    return v


def _deserialize_value(v: Any) -> Any:
    if isinstance(v, dict):
        if "__deque__" in v:
            return deque(
                (_deserialize_value(x) for x in v["__deque__"]), maxlen=v["maxlen"]
            )
        if "__tuple__" in v:
            return tuple(_deserialize_value(x) for x in v["__tuple__"])
        return {k: _deserialize_value(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_deserialize_value(x) for x in v]
    return v


def _get_policy_state(policy: ActionPolicy) -> dict[str, Any]:
    state_fn = getattr(policy, "state_dict", None)
    if callable(state_fn):
        return {"custom": state_fn()}
    return {"attrs": _serialize_value(vars(policy))}


def _set_policy_state(policy: ActionPolicy, state: Mapping[str, Any]) -> None:
    load_fn = getattr(policy, "load_state_dict", None)
    if "custom" in state and callable(load_fn):
        load_fn(state["custom"])
        return
    attrs = _deserialize_value(state["attrs"])
    for key, val in attrs.items():
        setattr(policy, key, val)


class CausalSaccadeStream:
    """Strict monocular causal FIFO stream over ``VideoFrameSource``s."""

    def __init__(
        self,
        sources: Mapping[str, VideoFrameSource]
        | Sequence[tuple[str, VideoFrameSource]],
        policy: ActionPolicy | str = "uniform",
        *,
        static_steps: int = 1,
        s_max: int = S_MAX,
        frame_dt: float = FRAME_DT,
        src_size: tuple[int, int] = SRC_SIZE,
        out_size: tuple[int, int] = OUT_SIZE,
        retention_radius: float = RETENTION_RADIUS,
        cutoff_radius: float = CUTOFF_RADIUS,
        decay_rate: float | None = None,
        policy_seed: int = 0,
        query_seed: int = 1,
    ) -> None:
        if isinstance(sources, Mapping):
            ordered = [(name, sources[name]) for name in sorted(sources)]
        else:
            ordered = list(sources)
        if not ordered:
            raise ValueError("sources must contain at least one video")
        for name, src in ordered:
            if len(src) < 1:
                raise ValueError(f"video {name!r} has 0 frames")
        if static_steps < 1:
            raise ValueError(f"static_steps must be >= 1, got {static_steps}")
        if s_max < 1:
            raise ValueError(f"s_max must be >= 1, got {s_max}")
        if not (0.0 < frame_dt < math.inf):
            raise ValueError(f"frame_dt must be finite and > 0, got {frame_dt!r}")

        self._video_names: tuple[str, ...] = tuple(name for name, _ in ordered)
        self._sources: tuple[VideoFrameSource, ...] = tuple(src for _, src in ordered)
        self._policy: ActionPolicy = (
            make_policy(policy) if isinstance(policy, str) else policy
        )
        self._static_steps = int(static_steps)
        self._s_max = int(s_max)
        self._frame_dt = float(frame_dt)
        self._src_size = (int(src_size[0]), int(src_size[1]))
        self._out_size = (int(out_size[0]), int(out_size[1]))
        self._retention_radius = float(retention_radius)
        self._cutoff_radius = float(cutoff_radius)
        self._decay_rate = decay_rate

        self._policy_gen = torch.Generator().manual_seed(int(policy_seed))
        self._query_gen = torch.Generator().manual_seed(int(query_seed))
        self._ring: deque[tuple[Tensor, Tensor]] = deque(maxlen=self._s_max + 1)

        self._total_frames = sum(len(s) for s in self._sources)
        self._video_idx = 0
        self._next_frame_idx = 0
        self._cur_frame_idx = 0
        self._sub_step = 0
        self._seg_id = -1
        self._steps_seen = 0
        self._frames_seen = 0
        self._loops = 0
        self._current_frame_f: Tensor | None = None
        self._frame_iter: Iterator[Tensor] = self._sources[0].iter_from(0)

    @classmethod
    def from_root(
        cls,
        root: Path,
        *,
        held_out: str = HELD_OUT_DEFAULT,
        policy: ActionPolicy | str = "uniform",
        static_steps: int = 1,
        s_max: int = S_MAX,
        frame_dt: float = FRAME_DT,
        src_size: tuple[int, int] = SRC_SIZE,
        out_size: tuple[int, int] = OUT_SIZE,
        retention_radius: float = RETENTION_RADIUS,
        cutoff_radius: float = CUTOFF_RADIUS,
        decay_rate: float | None = None,
        policy_seed: int = 0,
        query_seed: int = 1,
    ) -> CausalSaccadeStream:
        """Open all training videos under ``root`` (excluding ``held_out``)."""
        names = train_videos(root, held_out=held_out)
        sources = [(name, open_video_source(root, name)) for name in names]
        return cls(
            sources,
            policy=policy,
            static_steps=static_steps,
            s_max=s_max,
            frame_dt=frame_dt,
            src_size=src_size,
            out_size=out_size,
            retention_radius=retention_radius,
            cutoff_radius=cutoff_radius,
            decay_rate=decay_rate,
            policy_seed=policy_seed,
            query_seed=query_seed,
        )

    @property
    def static_steps(self) -> int:
        """Number of saccade steps per video frame (32 in S1, 1 in S2)."""
        return self._static_steps

    @property
    def s_max(self) -> int:
        """Maximum causal FIFO ring lag in steps."""
        return self._s_max

    @property
    def dt_step(self) -> float:
        """Duration of one stream step in seconds."""
        return self._frame_dt

    @property
    def total_frames(self) -> int:
        """Total frames across one full loop of training videos."""
        return self._total_frames

    @property
    def total_video_sec(self) -> float:
        """Total duration of one full video loop, in seconds."""
        return self._total_frames * self._frame_dt

    @property
    def video_sec(self) -> float:
        """Cumulative video seconds observed so far."""
        return self._frames_seen * self._frame_dt

    @property
    def video_loops(self) -> float:
        """Fractional number of full training-video loops traversed."""
        return self._frames_seen / self._total_frames

    @property
    def steps_seen(self) -> int:
        """Total stream steps emitted."""
        return self._steps_seen

    @property
    def frames_seen(self) -> int:
        """Total video frames consumed."""
        return self._frames_seen

    @property
    def video_names(self) -> tuple[str, ...]:
        """Ordered tuple of video names in the loop."""
        return self._video_names

    def current_location(self) -> tuple[str, int]:
        """Return ``(video_name, frame_idx)`` of the most recently observed frame."""
        return self._video_names[self._video_idx], self._cur_frame_idx

    def _pull_frame(self) -> bool:
        is_new_video = self._steps_seen == 0
        try:
            frame = next(self._frame_iter)
        except StopIteration:
            self._video_idx = (self._video_idx + 1) % len(self._sources)
            if self._video_idx == 0:
                self._loops += 1
            self._next_frame_idx = 0
            self._frame_iter = self._sources[self._video_idx].iter_from(0)
            frame = next(self._frame_iter)
            is_new_video = True

        expected_shape = (3, self._src_size[1], self._src_size[0])
        if tuple(frame.shape) != expected_shape:
            raise ValueError(
                f"frame shape {tuple(frame.shape)} from "
                f"{self._video_names[self._video_idx]!r} does not match expected "
                f"{expected_shape}"
            )
        self._cur_frame_idx = self._next_frame_idx
        self._next_frame_idx += 1
        self._frames_seen += 1
        self._current_frame_f = frame.unsqueeze(0).float() / 255.0
        return is_new_video

    def _sample_glimpse(self, frame_f: Tensor) -> tuple[Tensor, Tensor]:
        ax, ay = self._policy.step(self._policy_gen)
        action = torch.tensor([ax, ay], dtype=torch.float32)
        focus = action_to_focus(action.unsqueeze(0), self._src_size)
        warped = focus_resize(
            frame_f,
            focus,
            retention_radius=self._retention_radius,
            cutoff_radius=self._cutoff_radius,
            out_size=self._out_size,
            decay_rate=self._decay_rate,
        )[0]
        obs = (warped * 255.0).round().clamp(0, 255).to(torch.uint8).contiguous()
        return action, obs

    def _draw_query(
        self, curr_action: Tensor, curr_obs: Tensor
    ) -> tuple[bool, bool, int, int, int, Tensor, Tensor]:
        avail_in_seg = len(self._ring) - 1
        if avail_in_seg <= 0:
            return False, False, 0, 0, 0, curr_action, curr_obs

        d_max = min(self._s_max, avail_in_seg)
        is_past = bool(int(torch.randint(2, (1,), generator=self._query_gen).item()))
        if d_max == 1:
            d = 1
        else:
            u = float(
                torch.rand((), generator=self._query_gen, dtype=torch.float64).item()
            )
            d = max(1, min(d_max, round(math.exp(u * math.log(d_max)))))

        if not is_past:
            src_offset = d
            tgt_offset = 0
            delta_t = 0 if self._static_steps > 1 else d
            tgt_action, tgt_obs = curr_action, curr_obs
        else:
            src_offset = 0
            tgt_offset = d
            delta_t = 0 if self._static_steps > 1 else -d
            tgt_action, tgt_obs = self._ring[-1 - d]
        return True, is_past, src_offset, tgt_offset, delta_t, tgt_action, tgt_obs

    def next_step(self) -> SaccadeStep:
        """Advance one monocular step and return a ``SaccadeStep``."""
        if self._current_frame_f is None:
            is_new_video = self._pull_frame()
            is_new_segment = is_new_video or (self._static_steps > 1)
        else:
            is_new_segment = False

        assert self._current_frame_f is not None
        if is_new_segment:
            self._seg_id += 1
            self._ring.clear()
            self._policy.reset(self._policy_gen)

        action, obs = self._sample_glimpse(self._current_frame_f)
        self._ring.append((action, obs))
        (
            query_valid,
            is_past,
            src_offset,
            tgt_offset,
            delta_t,
            tgt_action,
            tgt_obs,
        ) = self._draw_query(action, obs)

        step = SaccadeStep(
            obs=obs,
            action=action,
            reset=is_new_segment,
            seg_id=self._seg_id,
            video_idx=self._video_idx,
            frame_idx=self._cur_frame_idx,
            query_valid=query_valid,
            is_past=is_past,
            src_offset=src_offset,
            tgt_offset=tgt_offset,
            delta_t=delta_t,
            target_action=tgt_action,
            target_obs=tgt_obs,
        )
        self._sub_step = (self._sub_step + 1) % self._static_steps
        if self._sub_step == 0:
            self._current_frame_f = None
        self._steps_seen += 1
        return step

    def next_chunk(self, chunk_size: int) -> SaccadeChunk:
        """Collect ``chunk_size`` consecutive ``next_step()``s into a ``SaccadeChunk``."""
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        steps = [self.next_step() for _ in range(chunk_size)]
        return SaccadeChunk(
            obs=torch.stack([s.obs for s in steps]),
            action=torch.stack([s.action for s in steps]),
            reset=torch.tensor([s.reset for s in steps], dtype=torch.bool),
            seg_id=torch.tensor([s.seg_id for s in steps], dtype=torch.long),
            video_idx=torch.tensor([s.video_idx for s in steps], dtype=torch.long),
            frame_idx=torch.tensor([s.frame_idx for s in steps], dtype=torch.long),
            query_valid=torch.tensor([s.query_valid for s in steps], dtype=torch.bool),
            is_past=torch.tensor([s.is_past for s in steps], dtype=torch.bool),
            src_offset=torch.tensor([s.src_offset for s in steps], dtype=torch.long),
            tgt_offset=torch.tensor([s.tgt_offset for s in steps], dtype=torch.long),
            delta_t=torch.tensor([s.delta_t for s in steps], dtype=torch.long),
            target_action=torch.stack([s.target_action for s in steps]),
            target_obs=torch.stack([s.target_obs for s in steps]),
        )

    def state_dict(self) -> dict[str, Any]:
        """Serializable state for bit-exact stream resumption."""
        return {
            "video_names": list(self._video_names),
            "static_steps": self._static_steps,
            "s_max": self._s_max,
            "video_idx": self._video_idx,
            "next_frame_idx": self._next_frame_idx,
            "cur_frame_idx": self._cur_frame_idx,
            "sub_step": self._sub_step,
            "seg_id": self._seg_id,
            "steps_seen": self._steps_seen,
            "frames_seen": self._frames_seen,
            "loops": self._loops,
            "ring": [(a.clone(), o.clone()) for a, o in self._ring],
            "policy_gen": self._policy_gen.get_state(),
            "query_gen": self._query_gen.get_state(),
            "policy": _get_policy_state(self._policy),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore stream state from ``state_dict``."""
        if tuple(state["video_names"]) != self._video_names:
            raise ValueError(
                f"video_names mismatch: state has {state['video_names']}, "
                f"stream has {list(self._video_names)}"
            )
        if int(state["static_steps"]) != self._static_steps:
            raise ValueError(
                f"static_steps mismatch: state has {state['static_steps']}, "
                f"stream has {self._static_steps}"
            )
        if int(state["s_max"]) != self._s_max:
            raise ValueError(
                f"s_max mismatch: state has {state['s_max']}, stream has {self._s_max}"
            )

        self._video_idx = int(state["video_idx"])
        self._next_frame_idx = int(state["next_frame_idx"])
        self._cur_frame_idx = int(state["cur_frame_idx"])
        self._sub_step = int(state["sub_step"])
        self._seg_id = int(state["seg_id"])
        self._steps_seen = int(state["steps_seen"])
        self._frames_seen = int(state["frames_seen"])
        self._loops = int(state["loops"])

        self._ring.clear()
        for a, o in state["ring"]:
            self._ring.append((a.clone(), o.clone()))

        self._policy_gen.set_state(state["policy_gen"])
        self._query_gen.set_state(state["query_gen"])
        _set_policy_state(self._policy, state["policy"])

        self._frame_iter = self._sources[self._video_idx].iter_from(
            self._next_frame_idx
        )
        if self._sub_step > 0:
            frame = self._sources[self._video_idx].read_slice([self._cur_frame_idx])[0]
            self._current_frame_f = frame.unsqueeze(0).float() / 255.0
        else:
            self._current_frame_f = None
