"""Oracle tests for exp.saccade.stream (strict monocular causal FIFO stream)."""

import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

from exp.lib.video_io import INDEX, U8Writer
from exp.saccade.data import (
    JpegPackReader,
    JpegPackWriter,
    SyntheticVideoSource,
    VideoFrameSource,
)
from exp.saccade.fovea import action_to_focus, focus_resize, focus_resize_multi
from exp.saccade.policies import POLICY_NAMES
from exp.saccade.stream import (
    CUTOFF_RADIUS,
    OUT_SIZE,
    RETENTION_RADIUS,
    SRC_SIZE,
    BatchedStaticSaccadeStream,
    CausalSaccadeStream,
    PretrainBatchPrefetcher,
    SaccadeChunk,
    SaccadeStep,
)


class _SpyVideoSource:
    """Wraps a VideoFrameSource to record every frame index ever read."""

    def __init__(self, inner: VideoFrameSource) -> None:
        self._inner = inner
        self.accessed: list[int] = []

    def __len__(self) -> int:
        return len(self._inner)

    def iter_from(self, start_frame: int = 0) -> Iterator[Tensor]:
        for offset, frame in enumerate(self._inner.iter_from(start_frame)):
            self.accessed.append(start_frame + offset)
            yield frame

    def read_slice(self, indices: Sequence[int]) -> Tensor:
        self.accessed.extend(indices)
        return self._inner.read_slice(indices)


@dataclass(frozen=True)
class _ObsRecord:
    seg_id: int
    video_idx: int
    frame_idx: int
    action: Tensor
    obs: Tensor


class TestStrictCausalityAndZeroFuturePeek:
    @pytest.mark.parametrize("static_steps", [1, 4])
    def test_zero_future_peek_and_sensor_quantization_oracle(self, static_steps: int):
        s0 = _SpyVideoSource(SyntheticVideoSource(5, height=480, width=854, seed=1))
        s1 = _SpyVideoSource(SyntheticVideoSource(4, height=480, width=854, seed=2))
        stream = CausalSaccadeStream(
            [("v0", s0), ("v1", s1)],
            policy="uniform",
            static_steps=static_steps,
            s_max=4,
            policy_seed=10,
            query_seed=20,
        )

        # Before stepping, at most 0 frames have been pulled.
        assert s0.accessed == []
        assert s1.accessed == []

        # Step through v0 without touching v1.
        total_v0_steps = 5 * static_steps
        for step_idx in range(total_v0_steps):
            step = stream.next_step()
            assert step.video_idx == 0
            assert step.frame_idx == step_idx // static_steps
            assert max(s0.accessed) == step.frame_idx
            assert s1.accessed == []

            # Oracle: verify quantized sensor output matches fovea.focus_resize bit-for-bit.
            raw_frame = (
                s0._inner.read_slice([step.frame_idx])[0].unsqueeze(0).float() / 255.0
            )
            focus = action_to_focus(step.action.unsqueeze(0), SRC_SIZE)
            warped = focus_resize(
                raw_frame,
                focus,
                retention_radius=RETENTION_RADIUS,
                cutoff_radius=CUTOFF_RADIUS,
                out_size=OUT_SIZE,
                decay_rate=None,
            )[0]
            expected_obs = (warped * 255.0).round().clamp(0, 255).to(torch.uint8)
            assert step.obs.dtype == torch.uint8
            assert step.obs.shape == (3, 128, 128)
            assert torch.equal(step.obs, expected_obs)

        # Next step cuts into v1 frame 0 with reset=True.
        cut_step = stream.next_step()
        assert cut_step.video_idx == 1
        assert cut_step.frame_idx == 0
        assert cut_step.reset is True
        assert cut_step.query_valid is False
        assert s1.accessed == [0]

    def test_zero_cross_video_pairing_across_cuts_and_loop_wrap(self):
        s0 = SyntheticVideoSource(6, height=480, width=854, seed=10)
        s1 = SyntheticVideoSource(5, height=480, width=854, seed=20)
        stream = CausalSaccadeStream(
            [("v0", s0), ("v1", s1)],
            policy="roomba",
            static_steps=1,
            s_max=8,
            policy_seed=3,
            query_seed=7,
        )

        history: list[_ObsRecord] = []
        # Run 2.5 loops (28 steps) to traverse cuts and loop wraps.
        for k in range(28):
            st = stream.next_step()
            history.append(
                _ObsRecord(
                    seg_id=st.seg_id,
                    video_idx=st.video_idx,
                    frame_idx=st.frame_idx,
                    action=st.action,
                    obs=st.obs,
                )
            )
            is_cut = k in (0, 6, 11, 17, 22)
            assert st.reset is is_cut
            if is_cut:
                assert st.query_valid is False
                assert st.delta_t == 0
                assert st.src_offset == 0
                assert st.tgt_offset == 0
            else:
                assert st.query_valid is True
                src_rec = history[k - st.src_offset]
                tgt_rec = history[k - st.tgt_offset]
                assert src_rec.seg_id == st.seg_id
                assert tgt_rec.seg_id == st.seg_id
                assert src_rec.video_idx == st.video_idx
                assert tgt_rec.video_idx == st.video_idx
                assert torch.equal(st.target_action, tgt_rec.action)
                assert torch.equal(st.target_obs, tgt_rec.obs)
                if st.is_past:
                    assert st.src_offset == 0
                    assert st.tgt_offset == -st.delta_t > 0
                else:
                    assert st.tgt_offset == 0
                    assert st.src_offset == st.delta_t > 0


class TestS1AndS2Modes:
    def test_s1_static_steps_32_emits_two_l16_chunks_per_frame(self):
        src = SyntheticVideoSource(3, height=480, width=854, seed=5)
        stream = CausalSaccadeStream(
            {"v0": src},
            policy="r2",
            static_steps=32,
            s_max=64,
            policy_seed=11,
            query_seed=12,
        )

        for frame_idx in range(3):
            c0 = stream.next_chunk(16)
            c1 = stream.next_chunk(16)
            assert bool(c0.reset[0]) is True
            assert not bool(c0.reset[1:].any())
            assert bool(c0.query_valid[0]) is False
            assert bool(c0.query_valid[1:].all())
            assert not bool(c1.reset.any())
            assert bool(c1.query_valid.all())

            # All 32 steps belong to the same frame and segment, with delta_t == 0.
            assert bool((c0.frame_idx == frame_idx).all())
            assert bool((c1.frame_idx == frame_idx).all())
            assert bool((c0.seg_id == frame_idx).all())
            assert bool((c1.seg_id == frame_idx).all())
            assert bool((c0.delta_t == 0).all())
            assert bool((c1.delta_t == 0).all())

            # Query offsets never exceed within-frame step position.
            for j in range(1, 16):
                assert 1 <= max(int(c0.src_offset[j]), int(c0.tgt_offset[j])) <= j
            for j in range(16):
                step_in_frame = 16 + j
                d = max(int(c1.src_offset[j]), int(c1.tgt_offset[j]))
                assert 1 <= d <= step_in_frame

    def test_s2_query_balance_and_log_uniform_lag_statistics(self):
        src = SyntheticVideoSource(600, height=64, width=96, seed=9)
        stream = CausalSaccadeStream(
            {"v0": src},
            policy="uniform",
            static_steps=1,
            s_max=32,
            src_size=(96, 64),
            out_size=(32, 32),
            retention_radius=6.0,
            cutoff_radius=40.0,
            policy_seed=1,
            query_seed=2,
        )
        chunk = stream.next_chunk(600)
        valid = chunk.query_valid
        assert not bool(valid[0])
        assert bool(valid[1:].all())

        past_frac = float(chunk.is_past[valid].float().mean())
        assert 0.40 <= past_frac <= 0.60

        lags = torch.where(chunk.is_past, chunk.tgt_offset, chunk.src_offset)[32:]
        assert int(lags.min()) == 1
        assert int(lags.max()) <= 32
        # Log-uniform median on [1, 32] is ~sqrt(32) = 5.66 (linear would be ~16.5).
        median_lag = float(lags.float().median())
        assert 3.0 <= median_lag <= 9.0

    def test_div2k_u8_720p_static_steps_32_stream_and_resume(self, tmp_path: Path):
        root = tmp_path / "div2k"
        tr_src = SyntheticVideoSource(3, height=720, width=1280, seed=13)
        va_src = SyntheticVideoSource(1, height=720, width=1280, seed=14)
        with U8Writer(root / "train", (3, 720, 1280), {"split": "train"}) as w:
            for f in tr_src.iter_from(0):
                w.append(f)
        with U8Writer(root / "valid", (3, 720, 1280), {"split": "valid"}) as w:
            for f in va_src.iter_from(0):
                w.append(f)
        (root / INDEX).write_text(
            '{"format": "u8", "fps": 1.0, "width": 1280, "height": 720, '
            '"videos": {"train": {"format": "u8", "frames": 3}, '
            '"valid": {"format": "u8", "frames": 1}}}'
        )

        def _make() -> CausalSaccadeStream:
            return CausalSaccadeStream.from_root(
                root,
                held_out="valid",
                policy="r2",
                static_steps=32,
                s_max=64,
                frame_dt=0.1,
                src_size=(1280, 720),
                out_size=(128, 128),
                retention_radius=32.0,
                cutoff_radius=720.0,
                policy_seed=5,
                query_seed=6,
            )

        stream = _make()
        assert stream.video_names == ("train",)
        assert stream.total_frames == 3

        # 3 images * 32 steps = 96 steps = 6 chunks of L=16; chunk 6 wraps to frame 0.
        chunks = [stream.next_chunk(16) for _ in range(7)]
        for img_idx in range(3):
            c0 = chunks[2 * img_idx]
            c1 = chunks[2 * img_idx + 1]
            assert bool(c0.reset[0]) is True
            assert not bool(c0.reset[1:].any())
            assert not bool(c1.reset.any())
            assert bool((c0.frame_idx == img_idx).all())
            assert bool((c1.frame_idx == img_idx).all())
            assert bool((c0.delta_t == 0).all())
            assert bool((c1.delta_t == 0).all())
        wrap = chunks[6]
        assert bool(wrap.reset[0]) is True
        assert bool((wrap.frame_idx == 0).all())
        assert int(wrap.seg_id[0]) == 3

        # Mid-frame resume parity over U8FrameSource.
        ref = _make()
        for _ in range(19):
            ref.next_step()
        resumed = _make()
        resumed.load_state_dict(ref.state_dict())
        tail_ref = ref.next_chunk(16)
        tail_res = resumed.next_chunk(16)
        assert torch.equal(tail_ref.obs, tail_res.obs)
        assert torch.equal(tail_ref.target_obs, tail_res.target_obs)
        assert torch.equal(tail_ref.reset, tail_res.reset)

    def test_mismatched_src_size_raises_on_first_step(self):
        stream = CausalSaccadeStream(
            {"v0": SyntheticVideoSource(2, height=720, width=1280, seed=1)},
            src_size=(854, 480),
        )
        with pytest.raises(ValueError, match="does not match expected"):
            stream.next_step()


class TestChunkEquivalence:
    @pytest.mark.parametrize("static_steps", [1, 32])
    @pytest.mark.parametrize("chunk_len", [10, 16])
    def test_next_chunk_matches_next_step_bit_for_bit(
        self, static_steps: int, chunk_len: int
    ):
        def _make() -> CausalSaccadeStream:
            return CausalSaccadeStream(
                [
                    ("a", SyntheticVideoSource(7, height=120, width=160, seed=1)),
                    ("b", SyntheticVideoSource(5, height=120, width=160, seed=2)),
                ],
                policy="fixation_saccade",
                static_steps=static_steps,
                s_max=12,
                src_size=(160, 120),
                out_size=(32, 32),
                retention_radius=8.0,
                cutoff_radius=60.0,
                policy_seed=101,
                query_seed=202,
            )

        s_single = _make()
        s_chunk = _make()
        total_steps = chunk_len * 5
        steps: list[SaccadeStep] = [s_single.next_step() for _ in range(total_steps)]
        chunks: list[SaccadeChunk] = [s_chunk.next_chunk(chunk_len) for _ in range(5)]

        cat = SaccadeChunk(
            obs=torch.cat([c.obs for c in chunks]),
            action=torch.cat([c.action for c in chunks]),
            reset=torch.cat([c.reset for c in chunks]),
            seg_id=torch.cat([c.seg_id for c in chunks]),
            video_idx=torch.cat([c.video_idx for c in chunks]),
            frame_idx=torch.cat([c.frame_idx for c in chunks]),
            query_valid=torch.cat([c.query_valid for c in chunks]),
            is_past=torch.cat([c.is_past for c in chunks]),
            src_offset=torch.cat([c.src_offset for c in chunks]),
            tgt_offset=torch.cat([c.tgt_offset for c in chunks]),
            delta_t=torch.cat([c.delta_t for c in chunks]),
            target_action=torch.cat([c.target_action for c in chunks]),
            target_obs=torch.cat([c.target_obs for c in chunks]),
        )

        assert torch.equal(cat.obs, torch.stack([s.obs for s in steps]))
        assert torch.equal(cat.action, torch.stack([s.action for s in steps]))
        assert torch.equal(
            cat.reset, torch.tensor([s.reset for s in steps], dtype=torch.bool)
        )
        assert torch.equal(
            cat.seg_id, torch.tensor([s.seg_id for s in steps], dtype=torch.long)
        )
        assert torch.equal(
            cat.video_idx, torch.tensor([s.video_idx for s in steps], dtype=torch.long)
        )
        assert torch.equal(
            cat.frame_idx, torch.tensor([s.frame_idx for s in steps], dtype=torch.long)
        )
        assert torch.equal(
            cat.query_valid,
            torch.tensor([s.query_valid for s in steps], dtype=torch.bool),
        )
        assert torch.equal(
            cat.is_past, torch.tensor([s.is_past for s in steps], dtype=torch.bool)
        )
        assert torch.equal(
            cat.src_offset,
            torch.tensor([s.src_offset for s in steps], dtype=torch.long),
        )
        assert torch.equal(
            cat.tgt_offset,
            torch.tensor([s.tgt_offset for s in steps], dtype=torch.long),
        )
        assert torch.equal(
            cat.delta_t, torch.tensor([s.delta_t for s in steps], dtype=torch.long)
        )
        assert torch.equal(
            cat.target_action, torch.stack([s.target_action for s in steps])
        )
        assert torch.equal(cat.target_obs, torch.stack([s.target_obs for s in steps]))


class TestStateDictResume:
    @pytest.mark.parametrize(
        "policy_name", ["uniform", "r2", "roomba", "fixation_saccade", "ior"]
    )
    @pytest.mark.parametrize(
        ("static_steps", "pause_at"),
        [
            (1, 0),  # Before first step
            (1, 5),  # Mid-video in S2
            (1, 7),  # Exact video boundary in S2
            (8, 3),  # Mid-frame in S1
            (8, 8),  # Exact frame boundary in S1
        ],
    )
    def test_state_dict_resume_is_bit_exact(
        self, tmp_path, policy_name: str, static_steps: int, pause_at: int
    ):
        assert policy_name in POLICY_NAMES

        def _make() -> CausalSaccadeStream:
            return CausalSaccadeStream(
                [
                    ("v0", SyntheticVideoSource(7, height=96, width=128, seed=11)),
                    ("v1", SyntheticVideoSource(4, height=96, width=128, seed=22)),
                ],
                policy=policy_name,
                static_steps=static_steps,
                s_max=6,
                src_size=(128, 96),
                out_size=(32, 32),
                retention_radius=6.0,
                cutoff_radius=50.0,
                policy_seed=77,
                query_seed=88,
            )

        ref = _make()
        resumed = _make()

        for _ in range(pause_at):
            ref.next_step()

        ckpt_path = tmp_path / "stream.pt"
        torch.save(ref.state_dict(), ckpt_path)
        resumed.load_state_dict(torch.load(ckpt_path, weights_only=False))

        tail_ref = ref.next_chunk(20)
        tail_res = resumed.next_chunk(20)

        assert torch.equal(tail_ref.obs, tail_res.obs)
        assert torch.equal(tail_ref.action, tail_res.action)
        assert torch.equal(tail_ref.reset, tail_res.reset)
        assert torch.equal(tail_ref.seg_id, tail_res.seg_id)
        assert torch.equal(tail_ref.video_idx, tail_res.video_idx)
        assert torch.equal(tail_ref.frame_idx, tail_res.frame_idx)
        assert torch.equal(tail_ref.query_valid, tail_res.query_valid)
        assert torch.equal(tail_ref.is_past, tail_res.is_past)
        assert torch.equal(tail_ref.src_offset, tail_res.src_offset)
        assert torch.equal(tail_ref.tgt_offset, tail_res.tgt_offset)
        assert torch.equal(tail_ref.delta_t, tail_res.delta_t)
        assert torch.equal(tail_ref.target_action, tail_res.target_action)
        assert torch.equal(tail_ref.target_obs, tail_res.target_obs)
        assert ref.current_location() == resumed.current_location()
        assert ref.steps_seen == resumed.steps_seen
        assert ref.frames_seen == resumed.frames_seen


class TestLagSamplingAndBatchedStaticStream:
    def test_uniform_vs_log_uniform_lag_distribution(self):
        src = SyntheticVideoSource(600, height=64, width=96, seed=9)

        def _make(lag_sampling: str) -> CausalSaccadeStream:
            return CausalSaccadeStream(
                {"v0": src},
                policy="uniform",
                static_steps=1,
                s_max=32,
                src_size=(96, 64),
                out_size=(32, 32),
                retention_radius=6.0,
                cutoff_radius=40.0,
                lag_sampling=lag_sampling,
                policy_seed=1,
                query_seed=2,
            )

        s_log = _make("log_uniform")
        s_uni = _make("uniform")
        c_log = s_log.next_chunk(600)
        c_uni = s_uni.next_chunk(600)

        lags_log = torch.where(c_log.is_past, c_log.tgt_offset, c_log.src_offset)[32:]
        lags_uni = torch.where(c_uni.is_past, c_uni.tgt_offset, c_uni.src_offset)[32:]
        assert int(lags_uni.min()) == 1
        assert int(lags_uni.max()) == 32
        # Uniform median on [1, 32] is ~16.5; log-uniform median is ~5.66.
        assert 13.0 <= float(lags_uni.float().median()) <= 20.0
        assert 3.0 <= float(lags_log.float().median()) <= 9.0
        assert int((lags_uni > 16).sum()) > int((lags_log > 16).sum()) + 100

        with pytest.raises(ValueError, match="lag_sampling"):
            CausalSaccadeStream({"v0": src}, lag_sampling="exponential")

    @pytest.mark.parametrize("lag_sampling", ["log_uniform", "uniform"])
    @pytest.mark.parametrize(("static_steps", "chunk_size"), [(8, 4), (8, 8)])
    def test_batched_b1_matches_causal_stream_bit_for_bit(
        self, lag_sampling: str, static_steps: int, chunk_size: int
    ):
        src = SyntheticVideoSource(4, height=64, width=96, seed=17)
        causal = CausalSaccadeStream(
            {"v0": src},
            policy="r2",
            static_steps=static_steps,
            s_max=16,
            src_size=(96, 64),
            out_size=(32, 32),
            retention_radius=8.0,
            cutoff_radius=48.0,
            lag_sampling=lag_sampling,
            policy_seed=5,
            query_seed=7,
        )
        batched = BatchedStaticSaccadeStream(
            {"v0": src},
            policy="r2",
            batch_size=1,
            static_steps=static_steps,
            s_max=16,
            src_size=(96, 64),
            out_size=(32, 32),
            retention_radius=8.0,
            cutoff_radius=48.0,
            lag_sampling=lag_sampling,
            shuffle=False,
            policy_seed=5,
            query_seed=7,
        )

        # Traverse >1 full epoch to verify wrap parity as well.
        n_chunks = (5 * static_steps) // chunk_size
        for _ in range(n_chunks):
            c_ref = causal.next_chunk(chunk_size)
            raw = batched.next_batch_raw(chunk_size)
            focus = action_to_focus(raw.action, (96, 64))
            warped = focus_resize_multi(
                raw.frames_u8.float() / 255.0,
                focus,
                retention_radius=8.0,
                cutoff_radius=48.0,
                out_size=(32, 32),
                decay_rate=None,
            )[0]
            obs = (warped * 255.0).round().clamp(0, 255).to(torch.uint8)

            assert torch.equal(obs, c_ref.obs)
            assert torch.equal(raw.action[0], c_ref.action)
            assert torch.equal(raw.reset[0], c_ref.reset)
            assert torch.equal(raw.seg_id[0], c_ref.seg_id)
            assert torch.equal(raw.frame_idx[0], c_ref.frame_idx)
            assert torch.equal(raw.query_valid[0], c_ref.query_valid)
            assert torch.equal(raw.is_past[0], c_ref.is_past)
            assert torch.equal(raw.src_offset[0], c_ref.src_offset)
            assert torch.equal(raw.tgt_offset[0], c_ref.tgt_offset)
            assert torch.equal(raw.delta_t[0], c_ref.delta_t)
            assert torch.equal(raw.target_action[0], c_ref.target_action)

    def test_batched_b3_independent_policies_resets_and_epoch_shuffle(self):
        src = SyntheticVideoSource(10, height=64, width=96, seed=31)
        stream = BatchedStaticSaccadeStream(
            src,
            policy="r2",
            batch_size=3,
            static_steps=8,
            s_max=16,
            src_size=(96, 64),
            out_size=(32, 32),
            retention_radius=8.0,
            cutoff_radius=48.0,
            lag_sampling="uniform",
            shuffle=True,
            policy_seed=10,
            query_seed=20,
            shuffle_seed=30,
        )

        seen_frames: list[int] = []
        # 4 episodes of K=8 split into L=4 chunks -> 8 chunks -> 12 image draws.
        for ep in range(4):
            c0 = stream.next_batch_raw(4)
            c1 = stream.next_batch_raw(4)
            assert bool(c0.frame_changed.all())
            assert not bool(c1.frame_changed.any())
            assert torch.equal(c0.frames_u8, c1.frames_u8)

            assert bool(c0.reset[:, 0].all())
            assert not bool(c0.reset[:, 1:].any())
            assert not bool(c1.reset.any())
            assert not bool(c0.query_valid[:, 0].any())
            assert bool(c0.query_valid[:, 1:].all())
            assert bool(c1.query_valid.all())
            assert bool((c0.delta_t == 0).all())
            assert bool((c1.delta_t == 0).all())
            assert bool((c0.seg_id == ep).all())
            assert bool((c1.seg_id == ep).all())

            # Independent policies yield distinct trajectories across streams.
            assert not torch.equal(c0.action[0], c0.action[1])
            assert not torch.equal(c0.action[1], c0.action[2])
            seen_frames.extend(int(x) for x in c0.frame_idx[:, 0].tolist())

        # First 10 draws cover all 10 images in the epoch without replacement.
        assert len(seen_frames) == 12
        assert set(seen_frames[:10]) == set(range(10))
        assert seen_frames[:10] != list(range(10))
        assert stream.epoch == 1
        assert stream.frames_seen == 12
        assert stream.steps_seen == 3 * 4 * 8

    @pytest.mark.parametrize("pause_chunks", [0, 1, 2, 5])
    def test_batched_state_dict_resume_is_bit_exact(
        self, tmp_path: Path, pause_chunks: int
    ):
        def _make() -> BatchedStaticSaccadeStream:
            return BatchedStaticSaccadeStream(
                [
                    ("a", SyntheticVideoSource(5, height=64, width=96, seed=1)),
                    ("b", SyntheticVideoSource(4, height=64, width=96, seed=2)),
                ],
                policy="ior",
                batch_size=3,
                static_steps=6,
                s_max=8,
                src_size=(96, 64),
                out_size=(32, 32),
                retention_radius=6.0,
                cutoff_radius=40.0,
                lag_sampling="uniform",
                shuffle=True,
                policy_seed=101,
                query_seed=202,
                shuffle_seed=303,
            )

        ref = _make()
        resumed = _make()
        for _ in range(pause_chunks):
            ref.next_batch_raw(3)

        ckpt_path = tmp_path / "batched_stream.pt"
        torch.save(ref.state_dict(), ckpt_path)
        resumed.load_state_dict(torch.load(ckpt_path, weights_only=False))

        for _ in range(4):
            a = ref.next_batch_raw(3)
            b = resumed.next_batch_raw(3)
            assert torch.equal(a.frames_u8, b.frames_u8)
            assert torch.equal(a.frame_changed, b.frame_changed)
            assert torch.equal(a.action, b.action)
            assert torch.equal(a.reset, b.reset)
            assert torch.equal(a.seg_id, b.seg_id)
            assert torch.equal(a.frame_idx, b.frame_idx)
            assert torch.equal(a.query_valid, b.query_valid)
            assert torch.equal(a.is_past, b.is_past)
            assert torch.equal(a.src_offset, b.src_offset)
            assert torch.equal(a.tgt_offset, b.tgt_offset)
            assert torch.equal(a.delta_t, b.delta_t)
            assert torch.equal(a.target_action, b.target_action)
        assert ref.steps_seen == resumed.steps_seen
        assert ref.frames_seen == resumed.frames_seen
        assert ref.epoch == resumed.epoch


class _FailingSource:
    """VideoFrameSource wrapper that raises on read after ``fail_after`` calls."""

    def __init__(self, inner: VideoFrameSource, *, fail_after: int) -> None:
        self._inner = inner
        self._fail_after = fail_after
        self._calls = 0
        self.shape = getattr(inner, "shape", (3, 16, 24))

    def __len__(self) -> int:
        return len(self._inner)

    def iter_from(self, start_frame: int = 0) -> Iterator[Tensor]:
        return self._inner.iter_from(start_frame)

    def read_slice(self, indices: Sequence[int]) -> Tensor:
        self._calls += 1
        if self._calls > self._fail_after:
            raise RuntimeError("boom from prefetch worker")
        return self._inner.read_slice(indices)


class TestJpegPackReadHwcInto:
    def test_read_hwc_into_matches_read_frame_bit_exact_and_validates(
        self, tmp_path: Path
    ):
        src = SyntheticVideoSource(4, height=24, width=32, seed=9)
        pack_dir = tmp_path / "pack"
        with JpegPackWriter(pack_dir, (3, 24, 32), quality=95) as w:
            for f in src.iter_from(0):
                w.append(f)

        reader = JpegPackReader(pack_dir)
        buf_t = torch.empty((24, 32, 3), dtype=torch.uint8)
        buf_np = np.empty((24, 32, 3), dtype=np.uint8)

        for idx in range(len(reader)):
            ref_hwc = reader.read_frame(idx).permute(1, 2, 0).contiguous()
            reader.read_hwc_into(idx, buf_t)
            assert torch.equal(buf_t, ref_hwc)

            reader.read_hwc_into(idx, buf_np)
            assert torch.equal(torch.from_numpy(buf_np), ref_hwc)

        with pytest.raises(ValueError, match="out_hwc"):
            reader.read_hwc_into(0, torch.empty((3, 24, 32), dtype=torch.uint8))
        with pytest.raises(ValueError, match="out_hwc"):
            reader.read_hwc_into(0, torch.empty((24, 32, 3), dtype=torch.float32))
        with pytest.raises(ValueError, match="out_hwc"):
            reader.read_hwc_into(0, np.empty((24, 32, 4), dtype=np.uint8))
        with pytest.raises(ValueError, match="out_hwc"):
            reader.read_hwc_into(0, np.empty((24, 32, 3), dtype=np.float32))
        with pytest.raises(TypeError, match="numpy.ndarray or torch.Tensor"):
            reader.read_hwc_into(0, [0])  # type: ignore[arg-type]
        with pytest.raises(IndexError):
            reader.read_hwc_into(len(reader), buf_t)


class TestPretrainBatchPrefetcher:
    def _make_jpack(self, tmp_path: Path, n: int = 5) -> JpegPackReader:
        src = SyntheticVideoSource(n, height=20, width=28, seed=19)
        pack_dir = tmp_path / f"jpack_{n}"
        with JpegPackWriter(pack_dir, (3, 20, 28), quality=95) as w:
            for f in src.iter_from(0):
                w.append(f)
        return JpegPackReader(pack_dir)

    def test_unshuffled_and_shuffled_determinism(self, tmp_path: Path):
        reader = self._make_jpack(tmp_path, n=5)

        # Unshuffled sequence across epoch wrap (batch_size=3 over 5 frames).
        expected_order = [0, 1, 2, 3, 4, 0, 1, 2, 3]
        with PretrainBatchPrefetcher(
            reader, batch_size=3, device="cpu", seed=0, shuffle=False, pin_memory=False
        ) as pf:
            batches = [pf.next_batch() for _ in range(3)]
            assert pf.batches_consumed == 3
            assert pf.frames_seen == 9
            assert pf.epoch == 1
            assert pf.cursor == 4

        got_all = torch.cat(batches, dim=0)
        assert got_all.dtype == torch.float32
        assert got_all.shape == (9, 3, 20, 28)
        for pos, frame_idx in enumerate(expected_order):
            ref = reader.read_frame(frame_idx).to(torch.float32).div_(255.0)
            assert torch.equal(got_all[pos], ref)

        # Shuffled determinism: same seed -> bit-exact, different seed -> different.
        with (
            PretrainBatchPrefetcher(
                reader,
                batch_size=2,
                device="cpu",
                seed=42,
                shuffle=True,
                pin_memory=False,
            ) as p1,
            PretrainBatchPrefetcher(
                reader,
                batch_size=2,
                device="cpu",
                seed=42,
                shuffle=True,
                pin_memory=False,
            ) as p2,
            PretrainBatchPrefetcher(
                reader,
                batch_size=2,
                device="cpu",
                seed=99,
                shuffle=True,
                pin_memory=False,
            ) as p3,
        ):
            seq1 = [p1.next_batch() for _ in range(4)]
            seq2 = [p2.next_batch() for _ in range(4)]
            seq3 = [p3.next_batch() for _ in range(4)]

        for b1, b2 in zip(seq1, seq2, strict=True):
            assert torch.equal(b1, b2)
        assert not all(torch.equal(b1, b3) for b1, b3 in zip(seq1, seq3, strict=True))

    @pytest.mark.parametrize("pause_batches", [0, 1, 2, 4])
    def test_state_dict_resume_bit_exact_independent_of_lookahead(
        self, tmp_path: Path, pause_batches: int
    ):
        reader = self._make_jpack(tmp_path, n=5)
        with PretrainBatchPrefetcher(
            reader, batch_size=2, device="cpu", seed=17, shuffle=True, pin_memory=False
        ) as ref:
            for _ in range(pause_batches):
                ref.next_batch()
            # Allow background worker to fill both lookahead buffers before saving state.
            time.sleep(0.05)
            ckpt = tmp_path / "prefetcher.pt"
            torch.save(ref.state_dict(), ckpt)

            with PretrainBatchPrefetcher(
                reader,
                batch_size=2,
                device="cpu",
                seed=999,
                shuffle=True,
                pin_memory=False,
            ) as resumed:
                resumed.load_state_dict(torch.load(ckpt, weights_only=False))
                for _ in range(5):
                    assert torch.equal(ref.next_batch(), resumed.next_batch())
                assert ref.epoch == resumed.epoch
                assert ref.cursor == resumed.cursor
                assert ref.batches_consumed == resumed.batches_consumed

    def test_worker_exception_propagates_and_close_leaves_no_live_threads(self):
        before = {
            t.ident
            for t in threading.enumerate()
            if t.name == "PretrainBatchPrefetcher" and t.is_alive()
        }
        src = _FailingSource(
            SyntheticVideoSource(4, height=16, width=24, seed=5), fail_after=1
        )
        pf = PretrainBatchPrefetcher(
            src, batch_size=2, device="cpu", seed=0, shuffle=False, pin_memory=False
        )
        try:
            first = pf.next_batch()
            assert first.shape == (2, 3, 16, 24)
            with pytest.raises(RuntimeError, match="boom from prefetch worker"):
                pf.next_batch()
        finally:
            pf.close()

        after = {
            t.ident
            for t in threading.enumerate()
            if t.name == "PretrainBatchPrefetcher" and t.is_alive()
        }
        assert after == before
        with pytest.raises(RuntimeError, match="closed"):
            pf.next_batch()
