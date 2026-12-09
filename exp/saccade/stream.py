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

import bisect
import copy
import math
import threading
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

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
    "LAG_SAMPLINGS",
    "OUT_SIZE",
    "RETENTION_RADIUS",
    "S_MAX",
    "SRC_SIZE",
    "BatchedStaticRawChunk",
    "BatchedStaticSaccadeStream",
    "CausalSaccadeStream",
    "PretrainBatchPrefetcher",
    "SaccadeChunk",
    "SaccadeStep",
]

SRC_SIZE: tuple[int, int] = (FRAME_WIDTH, FRAME_HEIGHT)
OUT_SIZE: tuple[int, int] = (128, 128)
RETENTION_RADIUS = 28.0
CUTOFF_RADIUS = 480.0
S_MAX = 64
LAG_SAMPLINGS: tuple[str, ...] = ("log_uniform", "uniform")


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


def _sample_lag(d_max: int, lag_sampling: str, gen: torch.Generator) -> int:
    if d_max == 1:
        return 1
    if lag_sampling == "uniform":
        return int(torch.randint(1, d_max + 1, (1,), generator=gen).item())
    if lag_sampling == "log_uniform":
        u = float(torch.rand((), generator=gen, dtype=torch.float64).item())
        return max(1, min(d_max, round(math.exp(u * math.log(d_max)))))
    raise ValueError(
        f"lag_sampling must be one of {LAG_SAMPLINGS}, not {lag_sampling!r}"
    )


def _normalize_sources(
    sources: VideoFrameSource
    | Mapping[str, VideoFrameSource]
    | Sequence[tuple[str, VideoFrameSource]],
) -> list[tuple[str, VideoFrameSource]]:
    if isinstance(sources, Mapping):
        ordered = [(name, sources[name]) for name in sorted(sources)]
    elif isinstance(sources, Sequence):
        ordered = list(sources)
    else:
        ordered = [("train", sources)]
    if not ordered:
        raise ValueError("sources must contain at least one video")
    for name, src in ordered:
        if len(src) < 1:
            raise ValueError(f"video {name!r} has 0 frames")
    return ordered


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
        lag_sampling: str = "log_uniform",
        policy_seed: int = 0,
        query_seed: int = 1,
    ) -> None:
        ordered = _normalize_sources(sources)
        if static_steps < 1:
            raise ValueError(f"static_steps must be >= 1, got {static_steps}")
        if s_max < 1:
            raise ValueError(f"s_max must be >= 1, got {s_max}")
        if not (0.0 < frame_dt < math.inf):
            raise ValueError(f"frame_dt must be finite and > 0, got {frame_dt!r}")
        if lag_sampling not in LAG_SAMPLINGS:
            raise ValueError(
                f"lag_sampling must be one of {LAG_SAMPLINGS}, not {lag_sampling!r}"
            )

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
        self._lag_sampling = str(lag_sampling)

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
        lag_sampling: str = "log_uniform",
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
            lag_sampling=lag_sampling,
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
        d = _sample_lag(d_max, self._lag_sampling, self._query_gen)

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
            "lag_sampling": self._lag_sampling,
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
        saved_lag = str(state.get("lag_sampling", "log_uniform"))
        if saved_lag != self._lag_sampling:
            raise ValueError(
                f"lag_sampling mismatch: state has {saved_lag!r}, "
                f"stream has {self._lag_sampling!r}"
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


@dataclass(frozen=True)
class BatchedStaticRawChunk:
    """Raw CPU chunk emitted by ``BatchedStaticSaccadeStream.next_batch_raw(L)``.

    Attributes:
        frames_u8: ``(B_img, 3, H, W)`` uint8 source frames (newly pulled when
            ``frame_changed`` is ``True``, otherwise cached from the current episode).
        frame_changed: ``(B_img,)`` bool, ``True`` at ``sub_step == 0`` of each image.
        action: ``(B_img, L, 2)`` float32 gaze coordinates in ``[-1, 1]^2``.
        reset: ``(B_img, L)`` bool, ``True`` at step 0 of each new image episode.
        seg_id: ``(B_img, L)`` int64 per-stream monotonic segment counter.
        frame_idx: ``(B_img, L)`` int64 local frame index inside the source.
        query_valid: ``(B_img, L)`` bool, ``False`` at step 0 of each episode.
        is_past: ``(B_img, L)`` bool query direction.
        src_offset: ``(B_img, L)`` int64 steps backward to belief source ``b``.
        tgt_offset: ``(B_img, L)`` int64 steps backward to target ``(a_q, E_q)``.
        delta_t: ``(B_img, L)`` int64 signed time delta (always ``0`` for static images).
        target_action: ``(B_img, L, 2)`` float32 query target action ``a_q``.
    """

    frames_u8: Tensor
    frame_changed: Tensor
    action: Tensor
    reset: Tensor
    seg_id: Tensor
    frame_idx: Tensor
    query_valid: Tensor
    is_past: Tensor
    src_offset: Tensor
    tgt_offset: Tensor
    delta_t: Tensor
    target_action: Tensor


class BatchedStaticSaccadeStream:
    """Parallel independent static-image saccade streams for GPU-batched ``focus_resize``."""

    def __init__(
        self,
        sources: VideoFrameSource
        | Mapping[str, VideoFrameSource]
        | Sequence[tuple[str, VideoFrameSource]],
        policy: ActionPolicy | str = "uniform",
        *,
        batch_size: int = 1,
        static_steps: int = 32,
        s_max: int = S_MAX,
        frame_dt: float = FRAME_DT,
        src_size: tuple[int, int] = SRC_SIZE,
        out_size: tuple[int, int] = OUT_SIZE,
        retention_radius: float = RETENTION_RADIUS,
        cutoff_radius: float = CUTOFF_RADIUS,
        decay_rate: float | None = None,
        lag_sampling: str = "log_uniform",
        shuffle: bool = False,
        policy_seed: int = 0,
        query_seed: int = 1,
        shuffle_seed: int = 0,
    ) -> None:
        ordered = _normalize_sources(sources)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if static_steps < 2:
            raise ValueError(f"static_steps must be >= 2, got {static_steps}")
        if s_max < 1:
            raise ValueError(f"s_max must be >= 1, got {s_max}")
        if not (0.0 < frame_dt < math.inf):
            raise ValueError(f"frame_dt must be finite and > 0, got {frame_dt!r}")
        if lag_sampling not in LAG_SAMPLINGS:
            raise ValueError(
                f"lag_sampling must be one of {LAG_SAMPLINGS}, not {lag_sampling!r}"
            )

        self._video_names: tuple[str, ...] = tuple(name for name, _ in ordered)
        self._sources: tuple[VideoFrameSource, ...] = tuple(src for _, src in ordered)
        self._batch_size = int(batch_size)
        self._static_steps = int(static_steps)
        self._s_max = int(s_max)
        self._frame_dt = float(frame_dt)
        self._src_size = (int(src_size[0]), int(src_size[1]))
        self._out_size = (int(out_size[0]), int(out_size[1]))
        self._retention_radius = float(retention_radius)
        self._cutoff_radius = float(cutoff_radius)
        self._decay_rate = decay_rate
        self._lag_sampling = str(lag_sampling)
        self._shuffle = bool(shuffle)

        self._cum_lengths: list[int] = [0]
        for src in self._sources:
            self._cum_lengths.append(self._cum_lengths[-1] + len(src))
        self._total_frames = self._cum_lengths[-1]

        self._policies: list[ActionPolicy] = [
            make_policy(policy) if isinstance(policy, str) else copy.deepcopy(policy)
            for _ in range(self._batch_size)
        ]
        self._policy_gens: list[torch.Generator] = [
            torch.Generator().manual_seed(int(policy_seed) + 1000 * b)
            for b in range(self._batch_size)
        ]
        self._query_gens: list[torch.Generator] = [
            torch.Generator().manual_seed(int(query_seed) + 1000 * b)
            for b in range(self._batch_size)
        ]
        self._rings: list[deque[Tensor]] = [
            deque(maxlen=self._s_max + 1) for _ in range(self._batch_size)
        ]

        self._epoch_gen = torch.Generator().manual_seed(int(shuffle_seed))
        self._epoch = 0
        self._order = self._make_epoch_order()
        self._cursor = 0

        self._sub_step = 0
        self._seg_id: list[int] = [-1] * self._batch_size
        self._cur_global_idx: list[int] = [-1] * self._batch_size
        self._cur_frame_idx: list[int] = [0] * self._batch_size
        self._cur_frames_u8: Tensor | None = None
        self._steps_seen = 0
        self._frames_seen = 0

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def static_steps(self) -> int:
        return self._static_steps

    @property
    def s_max(self) -> int:
        return self._s_max

    @property
    def dt_step(self) -> float:
        return self._frame_dt

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def steps_seen(self) -> int:
        return self._steps_seen

    @property
    def frames_seen(self) -> int:
        return self._frames_seen

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def lag_sampling(self) -> str:
        return self._lag_sampling

    @property
    def shuffle(self) -> bool:
        return self._shuffle

    def _make_epoch_order(self) -> Tensor:
        if self._shuffle:
            return torch.randperm(self._total_frames, generator=self._epoch_gen)
        return torch.arange(self._total_frames, dtype=torch.long)

    def _deal_next_index(self) -> int:
        if self._cursor >= self._total_frames:
            self._epoch += 1
            self._order = self._make_epoch_order()
            self._cursor = 0
        idx = int(self._order[self._cursor].item())
        self._cursor += 1
        return idx

    def _read_global_frames(
        self, global_indices: Sequence[int]
    ) -> tuple[Tensor, list[int]]:
        by_src: dict[int, list[tuple[int, int]]] = {}
        local_indices = [0] * len(global_indices)
        for b, g_idx in enumerate(global_indices):
            src_idx = bisect.bisect_right(self._cum_lengths, g_idx) - 1
            local_idx = g_idx - self._cum_lengths[src_idx]
            local_indices[b] = local_idx
            by_src.setdefault(src_idx, []).append((b, local_idx))

        frames: list[Tensor | None] = [None] * len(global_indices)
        expected_shape = (3, self._src_size[1], self._src_size[0])
        for src_idx, items in by_src.items():
            batch_tensor = self._sources[src_idx].read_slice([loc for _, loc in items])
            for pos, (b, _) in enumerate(items):
                frame = batch_tensor[pos]
                if tuple(frame.shape) != expected_shape:
                    raise ValueError(
                        f"frame shape {tuple(frame.shape)} from "
                        f"{self._video_names[src_idx]!r} does not match expected "
                        f"{expected_shape}"
                    )
                frames[b] = frame
        stacked = torch.stack([f for f in frames if f is not None], dim=0)
        return stacked, local_indices

    def _draw_query(
        self, b: int, curr_action: Tensor
    ) -> tuple[bool, bool, int, int, int, Tensor]:
        ring = self._rings[b]
        avail_in_seg = len(ring) - 1
        if avail_in_seg <= 0:
            return False, False, 0, 0, 0, curr_action

        gen = self._query_gens[b]
        d_max = min(self._s_max, avail_in_seg)
        is_past = bool(int(torch.randint(2, (1,), generator=gen).item()))
        d = _sample_lag(d_max, self._lag_sampling, gen)
        if not is_past:
            return True, False, d, 0, 0, curr_action
        return True, True, 0, d, 0, ring[-1 - d]

    def next_batch_raw(self, chunk_size: int) -> BatchedStaticRawChunk:
        """Advance all ``B_img`` parallel streams by ``chunk_size`` steps without CPU warp."""
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if self._static_steps % chunk_size != 0:
            raise ValueError(
                f"static_steps ({self._static_steps}) must be a multiple of "
                f"chunk_size ({chunk_size})"
            )
        if self._sub_step + chunk_size > self._static_steps:
            raise ValueError(
                f"chunk_size ({chunk_size}) at sub_step={self._sub_step} would straddle "
                f"static_steps={self._static_steps}"
            )

        b_img = self._batch_size
        is_new_episode = self._sub_step == 0
        frame_changed = torch.full((b_img,), is_new_episode, dtype=torch.bool)
        if is_new_episode:
            self._cur_global_idx = [self._deal_next_index() for _ in range(b_img)]
            self._cur_frames_u8, self._cur_frame_idx = self._read_global_frames(
                self._cur_global_idx
            )
            self._frames_seen += b_img
            for b in range(b_img):
                self._seg_id[b] += 1
                self._rings[b].clear()
                self._policies[b].reset(self._policy_gens[b])

        assert self._cur_frames_u8 is not None
        action = torch.empty((b_img, chunk_size, 2), dtype=torch.float32)
        reset = torch.zeros((b_img, chunk_size), dtype=torch.bool)
        seg_id = torch.empty((b_img, chunk_size), dtype=torch.long)
        frame_idx = torch.empty((b_img, chunk_size), dtype=torch.long)
        query_valid = torch.zeros((b_img, chunk_size), dtype=torch.bool)
        is_past = torch.zeros((b_img, chunk_size), dtype=torch.bool)
        src_offset = torch.zeros((b_img, chunk_size), dtype=torch.long)
        tgt_offset = torch.zeros((b_img, chunk_size), dtype=torch.long)
        delta_t = torch.zeros((b_img, chunk_size), dtype=torch.long)
        target_action = torch.empty((b_img, chunk_size, 2), dtype=torch.float32)

        for t in range(chunk_size):
            is_start = is_new_episode and t == 0
            for b in range(b_img):
                ax, ay = self._policies[b].step(self._policy_gens[b])
                act_t = torch.tensor([ax, ay], dtype=torch.float32)
                self._rings[b].append(act_t)
                action[b, t] = act_t
                reset[b, t] = is_start
                seg_id[b, t] = self._seg_id[b]
                frame_idx[b, t] = self._cur_frame_idx[b]
                qv, ip, so, to, dt, ta = self._draw_query(b, act_t)
                query_valid[b, t] = qv
                is_past[b, t] = ip
                src_offset[b, t] = so
                tgt_offset[b, t] = to
                delta_t[b, t] = dt
                target_action[b, t] = ta

        self._sub_step = (self._sub_step + chunk_size) % self._static_steps
        self._steps_seen += b_img * chunk_size
        frames_out = (
            self._cur_frames_u8 if is_new_episode else self._cur_frames_u8.clone()
        )
        return BatchedStaticRawChunk(
            frames_u8=frames_out,
            frame_changed=frame_changed,
            action=action,
            reset=reset,
            seg_id=seg_id,
            frame_idx=frame_idx,
            query_valid=query_valid,
            is_past=is_past,
            src_offset=src_offset,
            tgt_offset=tgt_offset,
            delta_t=delta_t,
            target_action=target_action,
        )

    def state_dict(self) -> dict[str, Any]:
        """Serializable state for bit-exact stream resumption."""
        return {
            "video_names": list(self._video_names),
            "batch_size": self._batch_size,
            "static_steps": self._static_steps,
            "s_max": self._s_max,
            "lag_sampling": self._lag_sampling,
            "shuffle": self._shuffle,
            "total_frames": self._total_frames,
            "epoch": self._epoch,
            "order": self._order.clone(),
            "cursor": self._cursor,
            "epoch_gen": self._epoch_gen.get_state(),
            "sub_step": self._sub_step,
            "seg_id": list(self._seg_id),
            "cur_global_idx": list(self._cur_global_idx),
            "cur_frame_idx": list(self._cur_frame_idx),
            "steps_seen": self._steps_seen,
            "frames_seen": self._frames_seen,
            "rings": [[a.clone() for a in r] for r in self._rings],
            "policy_gens": [g.get_state() for g in self._policy_gens],
            "query_gens": [g.get_state() for g in self._query_gens],
            "policies": [_get_policy_state(p) for p in self._policies],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore batched stream state from ``state_dict``."""
        if tuple(state["video_names"]) != self._video_names:
            raise ValueError(
                f"video_names mismatch: state has {state['video_names']}, "
                f"stream has {list(self._video_names)}"
            )
        if int(state["batch_size"]) != self._batch_size:
            raise ValueError(
                f"batch_size mismatch: state has {state['batch_size']}, "
                f"stream has {self._batch_size}"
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
        if str(state["lag_sampling"]) != self._lag_sampling:
            raise ValueError(
                f"lag_sampling mismatch: state has {state['lag_sampling']!r}, "
                f"stream has {self._lag_sampling!r}"
            )
        if bool(state["shuffle"]) != self._shuffle:
            raise ValueError(
                f"shuffle mismatch: state has {state['shuffle']}, "
                f"stream has {self._shuffle}"
            )
        if int(state["total_frames"]) != self._total_frames:
            raise ValueError(
                f"total_frames mismatch: state has {state['total_frames']}, "
                f"stream has {self._total_frames}"
            )

        self._epoch = int(state["epoch"])
        self._order = state["order"].clone()
        self._cursor = int(state["cursor"])
        self._epoch_gen.set_state(state["epoch_gen"])
        self._sub_step = int(state["sub_step"])
        self._seg_id = [int(x) for x in state["seg_id"]]
        self._cur_global_idx = [int(x) for x in state["cur_global_idx"]]
        self._cur_frame_idx = [int(x) for x in state["cur_frame_idx"]]
        self._steps_seen = int(state["steps_seen"])
        self._frames_seen = int(state["frames_seen"])

        for b in range(self._batch_size):
            self._rings[b].clear()
            for a in state["rings"][b]:
                self._rings[b].append(a.clone())
            self._policy_gens[b].set_state(state["policy_gens"][b])
            self._query_gens[b].set_state(state["query_gens"][b])
            _set_policy_state(self._policies[b], state["policies"][b])

        if self._sub_step > 0:
            self._cur_frames_u8, _ = self._read_global_frames(self._cur_global_idx)
        else:
            self._cur_frames_u8 = None


def _infer_source_hw(source: VideoFrameSource) -> tuple[int, int]:
    shape = getattr(source, "shape", None)
    if shape is not None and len(shape) == 3:
        c, h, w = int(shape[0]), int(shape[1]), int(shape[2])
        if c != 3 or h < 1 or w < 1:
            raise ValueError(
                f"expected source shape (3, H>=1, W>=1), got {tuple(shape)}"
            )
        return h, w
    read_slice = getattr(source, "read_slice", None)
    if callable(read_slice):
        probe = read_slice([0])
        if not isinstance(probe, Tensor) or probe.ndim != 4 or probe.shape[1] != 3:
            raise ValueError(
                "expected read_slice([0]) to return (1, 3, H, W) tensor, "
                f"got {type(probe).__name__} {getattr(probe, 'shape', None)}"
            )
        return int(probe.shape[2]), int(probe.shape[3])
    read_frame = getattr(source, "read_frame", None)
    if callable(read_frame):
        probe = read_frame(0)
        if not isinstance(probe, Tensor) or probe.ndim != 3 or probe.shape[0] != 3:
            raise ValueError(
                "expected read_frame(0) to return (3, H, W) tensor, "
                f"got {type(probe).__name__} {getattr(probe, 'shape', None)}"
            )
        return int(probe.shape[1]), int(probe.shape[2])
    raise TypeError(
        "source must expose 'shape', 'read_slice', or 'read_frame' to infer frame dimensions"
    )


def _allocate_double_buffer(
    batch_size: int, height: int, width: int, *, want_pin: bool
) -> tuple[Tensor, bool]:
    shape = (2, batch_size, height, width, 3)
    if want_pin:
        try:
            return torch.empty(shape, dtype=torch.uint8, pin_memory=True), True
        except RuntimeError, NotImplementedError:
            pass
    return torch.empty(shape, dtype=torch.uint8), False


class PretrainBatchPrefetcher:
    """Double-buffered HWC uint8 background prefetcher for image pretraining.

    Decodes the next batch into an alternate CPU ``(B, H, W, 3)`` ``uint8``
    buffer (pinned on CUDA) on a dedicated ``GIL=off`` background thread, then
    transfers HWC ``uint8`` non-blocking to ``device`` and converts to
    ``(B, 3, H, W)`` ``float32`` in ``[0, 1]`` on the target device.

    ``state_dict()`` reflects only the logical cursor consumed by completed
    ``next_batch()`` calls (never lookahead batches), and ``load_state_dict()``
    drains the worker, discards prefetched buffers, and restarts prefetching
    from the exact restored cursor.
    """

    def __init__(
        self,
        source: VideoFrameSource,
        *,
        batch_size: int,
        device: torch.device | str,
        seed: int = 0,
        shuffle: bool = True,
        pin_memory: bool | None = None,
    ) -> None:
        total_frames = len(source)
        if total_frames < 1:
            raise ValueError(
                f"source must contain at least 1 frame, got {total_frames}"
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self._source = source
        self._total_frames = int(total_frames)
        self._batch_size = int(batch_size)
        self._device = torch.device(device)
        self._seed = int(seed)
        self._shuffle = bool(shuffle)
        self._height, self._width = _infer_source_hw(source)

        read_hwc_into = getattr(source, "read_hwc_into", None)
        read_frame = getattr(source, "read_frame", None)
        self._read_hwc_into: Callable[..., object] | None = (
            read_hwc_into if callable(read_hwc_into) else None
        )
        self._read_frame: Callable[..., object] | None = (
            read_frame if callable(read_frame) else None
        )

        want_pin = (
            self._device.type == "cuda" if pin_memory is None else bool(pin_memory)
        )
        self._bufs, self._pinned = _allocate_double_buffer(
            self._batch_size, self._height, self._width, want_pin=want_pin
        )
        self._h2d_events: tuple[Any, Any] | None = (
            (torch.cuda.Event(), torch.cuda.Event())
            if self._device.type == "cuda"
            else None
        )
        self._slot_events_recorded: list[bool] = [False, False]

        # Logical cursor owned exclusively by the main thread (consumed state).
        self._consumed_gen = torch.Generator().manual_seed(self._seed)
        self._consumed_epoch = 0
        self._consumed_order = self._make_epoch_order(self._consumed_gen)
        self._consumed_cursor = 0
        self._batches_consumed = 0

        # Background worker synchronization state.
        self._cv = threading.Condition()
        self._free_slots: deque[int] = deque()
        self._ready_slots: deque[tuple[int, BaseException | None]] = deque()
        self._stop_requested = False
        self._stop_event = threading.Event()
        self._closed = False
        self._worker_error: BaseException | None = None
        self._thread: threading.Thread | None = None

        # Prefetch cursor initialized from consumed cursor before starting worker.
        self._pf_gen = torch.Generator()
        self._pf_epoch = 0
        self._pf_order = self._consumed_order.clone()
        self._pf_cursor = 0
        self._start_worker()

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def epoch(self) -> int:
        return self._consumed_epoch

    @property
    def cursor(self) -> int:
        return self._consumed_cursor

    @property
    def shuffle(self) -> bool:
        return self._shuffle

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def pin_memory(self) -> bool:
        return self._pinned

    @property
    def batches_consumed(self) -> int:
        return self._batches_consumed

    @property
    def frames_seen(self) -> int:
        return self._batches_consumed * self._batch_size

    def _make_epoch_order(self, gen: torch.Generator) -> Tensor:
        if self._shuffle:
            return torch.randperm(self._total_frames, generator=gen)
        return torch.arange(self._total_frames, dtype=torch.long)

    def _deal_prefetch_index(self) -> int:
        if self._pf_cursor >= self._total_frames:
            self._pf_epoch += 1
            self._pf_order = self._make_epoch_order(self._pf_gen)
            self._pf_cursor = 0
        idx = int(self._pf_order[self._pf_cursor].item())
        self._pf_cursor += 1
        return idx

    def _advance_consumed(self, count: int) -> None:
        for _ in range(count):
            if self._consumed_cursor >= self._total_frames:
                self._consumed_epoch += 1
                self._consumed_order = self._make_epoch_order(self._consumed_gen)
                self._consumed_cursor = 0
            self._consumed_cursor += 1

    def _fill_slot(self, slot: int, indices: list[int]) -> None:
        buf_slot = self._bufs[slot]
        if self._read_hwc_into is not None:
            for i, idx in enumerate(indices):
                if self._stop_event.is_set():
                    return
                self._read_hwc_into(idx, buf_slot[i])
            return
        if self._read_frame is not None:
            expected = (3, self._height, self._width)
            for i, idx in enumerate(indices):
                if self._stop_event.is_set():
                    return
                frame = self._read_frame(idx)
                if not isinstance(frame, Tensor) or tuple(frame.shape) != expected:
                    raise ValueError(
                        f"frame {idx} shape {getattr(frame, 'shape', None)} does not match expected {expected}"
                    )
                buf_slot[i].copy_(frame.permute(1, 2, 0))
            return
        frames = self._source.read_slice(indices)
        expected_batch = (self._batch_size, 3, self._height, self._width)
        if tuple(frames.shape) != expected_batch:
            raise ValueError(
                f"read_slice shape {tuple(frames.shape)} does not match expected {expected_batch}"
            )
        buf_slot.copy_(frames.permute(0, 2, 3, 1))

    def _worker_loop(self) -> None:
        while True:
            with self._cv:
                while not self._stop_requested and not self._free_slots:
                    self._cv.wait()
                if self._stop_requested:
                    return
                slot = self._free_slots.popleft()
                need_sync = self._slot_events_recorded[slot]
                self._slot_events_recorded[slot] = False
                ev = self._h2d_events[slot] if self._h2d_events is not None else None

            if need_sync and ev is not None:
                ev.synchronize()

            exc: BaseException | None = None
            try:
                indices = [self._deal_prefetch_index() for _ in range(self._batch_size)]
                self._fill_slot(slot, indices)
            except BaseException as err:
                exc = err

            with self._cv:
                if self._stop_requested:
                    return
                self._ready_slots.append((slot, exc))
                self._cv.notify_all()
                if exc is not None:
                    return

    def _start_worker(self) -> None:
        self._pf_epoch = self._consumed_epoch
        self._pf_cursor = self._consumed_cursor
        self._pf_order = self._consumed_order.clone()
        self._pf_gen.set_state(self._consumed_gen.get_state())

        with self._cv:
            self._free_slots = deque([0, 1])
            self._ready_slots = deque()
            self._stop_requested = False
            self._stop_event.clear()
            self._worker_error = None
            self._thread = threading.Thread(
                target=self._worker_loop,
                daemon=True,
                name="PretrainBatchPrefetcher",
            )
            self._thread.start()

    def _stop_worker(self) -> None:
        with self._cv:
            self._stop_requested = True
            self._stop_event.set()
            self._cv.notify_all()
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join()
        with self._cv:
            self._free_slots.clear()
            self._ready_slots.clear()
            self._worker_error = None

    def next_batch(self) -> Tensor:
        """Return a ``(B, 3, H, W)`` float32 tensor in ``[0, 1]`` on ``device``."""
        with self._cv:
            if self._closed:
                raise RuntimeError("PretrainBatchPrefetcher is closed")
            while not self._ready_slots:
                if self._worker_error is not None:
                    raise self._worker_error
                if self._closed:
                    raise RuntimeError("PretrainBatchPrefetcher is closed")
                self._cv.wait()
            slot, exc = self._ready_slots.popleft()
            if exc is not None:
                self._worker_error = exc
                self._free_slots.append(slot)
                self._cv.notify_all()
                raise exc

        recorded_event = False
        try:
            hwc_dev = self._bufs[slot].to(self._device, non_blocking=True)
            if self._h2d_events is not None:
                self._h2d_events[slot].record(torch.cuda.current_stream(self._device))
                recorded_event = True
            out = hwc_dev.permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
        finally:
            with self._cv:
                if recorded_event:
                    self._slot_events_recorded[slot] = True
                self._free_slots.append(slot)
                self._cv.notify_all()

        self._advance_consumed(self._batch_size)
        self._batches_consumed += 1
        return out

    def state_dict(self) -> dict[str, Any]:
        """Return deterministic consumed logical cursor/shuffle state."""
        return {
            "batch_size": self._batch_size,
            "seed": self._seed,
            "shuffle": self._shuffle,
            "total_frames": self._total_frames,
            "height": self._height,
            "width": self._width,
            "epoch": self._consumed_epoch,
            "cursor": self._consumed_cursor,
            "order": self._consumed_order.clone(),
            "epoch_gen": self._consumed_gen.get_state().clone(),
            "batches_consumed": self._batches_consumed,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Stop prefetch worker, discard lookahead, and resume from ``state``."""
        if self._closed:
            raise RuntimeError("PretrainBatchPrefetcher is closed")
        if int(state["batch_size"]) != self._batch_size:
            raise ValueError(
                f"batch_size mismatch: state has {state['batch_size']}, "
                f"prefetcher has {self._batch_size}"
            )
        if bool(state["shuffle"]) != self._shuffle:
            raise ValueError(
                f"shuffle mismatch: state has {state['shuffle']}, "
                f"prefetcher has {self._shuffle}"
            )
        if int(state["total_frames"]) != self._total_frames:
            raise ValueError(
                f"total_frames mismatch: state has {state['total_frames']}, "
                f"prefetcher has {self._total_frames}"
            )
        if "height" in state and int(state["height"]) != self._height:
            raise ValueError(
                f"height mismatch: state has {state['height']}, "
                f"prefetcher has {self._height}"
            )
        if "width" in state and int(state["width"]) != self._width:
            raise ValueError(
                f"width mismatch: state has {state['width']}, "
                f"prefetcher has {self._width}"
            )
        order = state["order"]
        if not isinstance(order, Tensor) or tuple(order.shape) != (self._total_frames,):
            raise ValueError(
                f"order must be a 1D tensor of length {self._total_frames}"
            )
        cursor = int(state["cursor"])
        if cursor < 0 or cursor > self._total_frames:
            raise ValueError(
                f"cursor must lie in [0, {self._total_frames}], got {cursor}"
            )

        self._stop_worker()
        self._seed = int(state.get("seed", self._seed))
        self._consumed_epoch = int(state["epoch"])
        self._consumed_cursor = cursor
        self._consumed_order = order.clone()
        self._consumed_gen.set_state(state["epoch_gen"].clone())
        self._batches_consumed = int(state.get("batches_consumed", 0))
        self._start_worker()

    def close(self) -> None:
        """Signal the background prefetch thread to stop and join cleanly."""
        with self._cv:
            if self._closed:
                return
            self._closed = True
            self._stop_requested = True
            self._stop_event.set()
            self._cv.notify_all()
            thread = self._thread
            self._thread = None
        if thread is not None:
            thread.join()
        with self._cv:
            self._free_slots.clear()
            self._ready_slots.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
