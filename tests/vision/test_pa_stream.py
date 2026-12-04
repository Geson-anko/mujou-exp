"""Theoretical oracle tests for causal online streaming VAE -> PA (``exp.vision.pa_stream``).

1. **Strict causality & zero cross-video leakage**: across video boundaries and
   loop wraps, ``CausalG2Stream`` never accesses frames beyond the arrival
   instant, never pairs stacks from different videos, and flushes its FIFO ring
   at every video cut (emitting a spatial tube on the first valid stack).
2. **B=1 vs chunk c=10 bit-exact equivalence**: ``next_chunk(10)`` yields the
   exact same tensors, masks, lags, and resets as 10 sequential ``next_stack()``
   calls; ``state_dict`` / ``load_state_dict`` resumes identically.
3. **Float64 BP vs 3-node local PC-ALM parity (< 1e-10)**: under both
   ``RMSProp`` and ``AdamW`` (with weight decay, muP ``ScaledLR``, and
   ``TimeScaled``), 3-node ``VAEPAPC`` matches single-step ``pa_stream`` BP to
   machine precision across multi-step stream chunks, and ``TimeScaled(scale=c)``
   matches un-wrapped ``tau / c`` ODE steps identically.
4. **End-to-end trainer & eval checkpoint compatibility**: both ``bp`` and
   ``pc-alm`` stream runs write valid ``pa.json`` / ``val.jsonl`` / ``ckpt/``
   loadable by ``pa.load``, ``pa.h_fn``, ``pa.vae_fn``, ``pa.h_halves``, and
   ``pa.vae_halves``.
"""

import copy
import json
import math
from pathlib import Path

import mujou.pc as pc
import pytest
import torch
from torch import Tensor

import mujou
from exp.lib.tours.walking_tours import finalize
from exp.lib.video_io import U8Writer
from exp.vision import pa, pa_pc, pa_stream, tok_vae
from exp.vision.compose import from_dict
from exp.vision.jepa_iid import v16_config


def _write_tour_videos(root: Path, frames_by_video: dict[str, Tensor]) -> Path:
    size = next(iter(frames_by_video.values())).shape[-1]
    for name, frames in sorted(frames_by_video.items()):
        with U8Writer(
            root / name, (3, size, size), {"video": name, "fps": 10.0, "size": size}
        ) as writer:
            for f in frames:
                writer.append(f)
    return finalize(root, expected=list(frames_by_video))


def _stamped_videos(tmp_path: Path, lengths: dict[str, int], *, size: int = 16) -> Path:
    """Create synthetic videos where frame ``f`` of video ``v`` has channel 0 =
    ``base_v``, channel 1 = ``f // 256``, channel 2 = ``f % 256``."""
    data: dict[str, Tensor] = {}
    for idx, (name, length) in enumerate(sorted(lengths.items())):
        vid_id = 10 + 40 * idx
        fr = torch.zeros(length, 3, size, size, dtype=torch.uint8)
        for f in range(length):
            fr[f, 0].fill_(vid_id)
            fr[f, 1].fill_(f // 256)
            fr[f, 2].fill_(f % 256)
        data[name] = fr
    return _write_tour_videos(tmp_path / "stamped", data)


def _decode_frame(frame: Tensor) -> tuple[int, int]:
    """Return ``(vid_id, local_frame_idx)`` stamped into a single frame."""
    return int(frame[0, 0, 0]), int(frame[1, 0, 0]) * 256 + int(frame[2, 0, 0])


def _decode_stack_end(stack: Tensor) -> tuple[int, int]:
    """Return ``(vid_id, last_frame_idx)`` and assert chronological 8-frame run."""
    vid0, f0 = _decode_frame(stack[0])
    for t in range(1, len(stack)):
        vid_t, ft = _decode_frame(stack[t])
        assert vid_t == vid0
        assert ft == f0 + t
    return vid0, f0 + len(stack) - 1


def _small_128_videos(tmp_path: Path) -> Path:
    gen = torch.Generator().manual_seed(7)
    names = ["Amsterdam", "Bangkok", "Zurich", "Paris", "Tokyo"]
    data = {
        v: torch.randint(256, (96, 3, 128, 128), generator=gen, dtype=torch.uint8)
        for v in names
    }
    return _write_tour_videos(tmp_path / "tours128", data)


def _small_conf() -> dict:
    d = v16_config()
    d["device"] = "cpu"
    d["model"] |= {"width": 64, "patch": 8}
    return d


class TestCausalG2Stream:
    def test_strict_causality_and_zero_cross_video_leakage(self, tmp_path):
        root = _stamped_videos(
            tmp_path, {"Alpha": 48, "Beta": 52, "Gamma": 40, "Zurich": 32}
        )
        stream = pa_stream.CausalG2Stream(
            root,
            held_out="Zurich",
            frames=8,
            advance=8,
            times=4,
            grid=8,
            s_max=4,
            seed=9,
        )
        seen_kinds = {0: 0, 1: 0, 2: 0}
        seen_vids: set[int] = set()
        prev_vid: int | None = None
        prev_end = -1
        saw_wrap = False
        for _ in range(120):
            x_ctx, x_tgt, hid, pmask, ell, had_reset, kind = stream.next_stack()
            seen_kinds[kind] += 1
            vid_ctx, end_ctx = _decode_stack_end(x_ctx)
            vid_tgt, end_tgt = _decode_stack_end(x_tgt)
            seen_vids.add(vid_ctx)
            # Zero cross-video pairing ever.
            assert vid_ctx == vid_tgt

            # Arrival frame is always the newest (max) frame of the pair.
            arrival_end = max(end_ctx, end_tgt)
            if prev_vid is not None and (
                vid_ctx != prev_vid or arrival_end <= prev_end
            ):
                assert had_reset, (
                    "video transition/loop must flush buffer and set reset"
                )
                if vid_ctx < prev_vid:
                    saw_wrap = True
            if had_reset:
                assert kind == 2, (
                    "first stack after cut/reset must be tube (zero history)"
                )
                assert float(ell) == 0.0

            if kind == 2:
                assert torch.equal(x_ctx, x_tgt)
                assert torch.equal(hid, pmask)
                assert float(ell) == 0.0
            elif kind == 0:
                assert not bool(hid.any())
                assert bool(pmask.all())
                assert float(ell) > 0.0
                d = round(2.0 ** (float(ell) - 1.0))
                assert end_tgt - end_ctx == 8 * d
                assert end_tgt == arrival_end
            else:
                assert kind == 1
                assert not bool(hid.any())
                assert bool(pmask.all())
                assert float(ell) < 0.0
                d = round(2.0 ** (-float(ell) - 1.0))
                assert end_ctx - end_tgt == 8 * d
                assert end_ctx == arrival_end

            prev_vid, prev_end = vid_ctx, arrival_end

        assert saw_wrap
        assert len(seen_vids) == 3  # Zurich excluded; Alpha, Beta, Gamma visited
        assert all(v > 0 for v in seen_kinds.values())

    def test_chunk_matches_single_stream_bit_for_bit_and_resumes(self, tmp_path):
        root = _stamped_videos(tmp_path, {"Alpha": 64, "Beta": 72, "Zurich": 24})
        s1 = pa_stream.CausalG2Stream(root, held_out="Zurich", s_max=8, seed=13)
        s10 = pa_stream.CausalG2Stream(root, held_out="Zurich", s_max=8, seed=13)

        for _ in range(4):
            seq = [s1.next_stack() for _ in range(10)]
            xc, xt, hid, pm, el, rst, knd = s10.next_chunk(10)
            assert torch.equal(xc, torch.stack([r[0] for r in seq]))
            assert torch.equal(xt, torch.stack([r[1] for r in seq]))
            assert torch.equal(hid, torch.stack([r[2] for r in seq]))
            assert torch.equal(pm, torch.stack([r[3] for r in seq]))
            assert torch.equal(el, torch.stack([r[4] for r in seq]))
            assert torch.equal(rst, torch.tensor([r[5] for r in seq], dtype=torch.bool))
            assert torch.equal(knd, torch.tensor([r[6] for r in seq], dtype=torch.long))
        assert s1.video_sec == pytest.approx(s10.video_sec, abs=1e-12)
        assert s1.stacks_seen == s10.stacks_seen == 40

        saved = s1.state_dict()
        resumed = pa_stream.CausalG2Stream(root, held_out="Zurich", s_max=8, seed=999)
        resumed.load_state_dict(saved)
        for _ in range(12):
            a = s1.next_stack()
            b = resumed.next_stack()
            for ta, tb in zip(a[:5], b[:5], strict=True):
                assert torch.equal(ta, tb)
            assert a[5:] == b[5:]


class TestStreamBPvsPCALMParity:
    @pytest.mark.parametrize("optim_kind", ["rmsprop", "adamw"])
    @pytest.mark.parametrize("chunk_size", [1, 2])
    def test_float64_bp_matches_three_node_pcalm_and_timescaled_ode(
        self, tmp_path, optim_kind, chunk_size
    ):
        root = _small_128_videos(tmp_path)
        conf = from_dict(_small_conf())
        shape = tok_vae.SHAPES["t8c8"]
        vae_bp = tok_vae.build(shape, seed=3, device="cpu", width=8).double()
        mods_bp = pa.build(
            conf,
            seed=5,
            pred_width=64,
            pred_blocks=1,
            norm="hybrid",
            enc_width=64,
            enc_blocks=2,
            enc_mask_token=True,
        )
        for m in mods_bp.modules().values():
            m.to(torch.float64)
        vae_pc = copy.deepcopy(vae_bp)
        mods_pc = copy.deepcopy(mods_bp)

        stream_bp = pa_stream.CausalG2Stream(
            root, held_out="Zurich", frames=8, advance=8, s_max=4, seed=17
        )
        stream_pc = pa_stream.CausalG2Stream(
            root, held_out="Zurich", frames=8, advance=8, s_max=4, seed=17
        )

        tau_pc = pa_pc.default_tau()
        learn_interval = pa_pc.STEPS_PER_BATCH * tau_pc.period
        dt_stack = stream_bp.dt_stack
        wd = 0.01 if optim_kind == "adamw" else 0.0

        opts_bp = pa_stream.make_stream_optimizers(
            vae_bp,
            mods_bp,
            conf,
            optim_kind=optim_kind,
            tau=1e4,
            pa_tau=5e3,
            tau_m=40.0,
            tau_v=120.0,
            weight_decay=wd,
            time_scale=float(chunk_size),
            enc_width=64,
        )
        opts_pc = pa_stream.make_stream_optimizers(
            vae_pc,
            mods_pc,
            conf,
            optim_kind=optim_kind,
            tau=1e4,
            pa_tau=5e3,
            tau_m=40.0,
            tau_v=120.0,
            weight_decay=wd,
            time_scale=float(chunk_size) * (dt_stack / learn_interval),
            enc_width=64,
        )

        vae_p = list(vae_bp.parameters())
        enc_p = list(mods_bp.encoder.parameters())
        pred_p = list(mods_bp.predictor.parameters())
        b_vae = opts_bp["vae"].bind(vae_p)
        b_enc = opts_bp["pa_enc"].bind(enc_p)
        b_pred = opts_bp["pa_pred"].bind(pred_p)

        net = pa_pc.VAEPAPC(
            vae_pc,
            mods_pc,
            batch=chunk_size,
            frames=8,
            size=128,
            heads=conf.model.head_count,
            times=4,
            tau=tau_pc,
            optimizers=opts_pc,
            learn_interval=learn_interval,
            scaled=True,
            two_stack=True,
            beta=1.0,
            device="cpu",
        )

        gen_bp = torch.Generator().manual_seed(77)
        gen_pc = torch.Generator().manual_seed(77)
        ones = torch.ones(chunk_size, dtype=torch.bool)
        g = 128 // shape.patch

        with mujou.run_manually(net) as run:
            run.step(tau_pc.period)
            for s in range(3):
                xc, xt, hid, pm, ell, _, _ = stream_bp.next_chunk(chunk_size)
                xc2, xt2, hid2, pm2, ell2, _, _ = stream_pc.next_chunk(chunk_size)
                assert torch.equal(xc, xc2) and torch.equal(xt, xt2)

                u_bp = torch.rand(xc.shape, generator=gen_bp, dtype=torch.float64)
                eps_bp = torch.randn(
                    chunk_size,
                    4,
                    g,
                    g,
                    shape.channels,
                    generator=gen_bp,
                    dtype=torch.float64,
                )
                for p in [*vae_p, *enc_p, *pred_p]:
                    p.grad = None
                t_bp = pa.joint_terms(
                    vae_bp,
                    mods_bp,
                    xc,
                    u_bp,
                    eps_bp,
                    hid,
                    heads=conf.model.head_count,
                    times=4,
                    ell=ell,
                    x_target=xt,
                    pred_mask=pm,
                    beta=1.0,
                    precision="fp32",
                )
                t_bp["loss"].backward()
                # Write 0 drops pre-arrival warmup hops (1/2/3 periods at vae/enc/pred);
                # every subsequent write steps full dt_stack at all three nodes.
                k = pa_pc.STEPS_PER_BATCH
                w_vae = ((k - 1) / k if s == 0 else 1.0) * dt_stack
                w_enc = ((k - 2) / k if s == 0 else 1.0) * dt_stack
                w_pred = ((k - 3) / k if s == 0 else 1.0) * dt_stack
                b_vae.step_(
                    [
                        p.grad if p.grad is not None else torch.zeros_like(p)
                        for p in vae_p
                    ],
                    w_vae,
                )
                b_enc.step_(
                    [
                        p.grad if p.grad is not None else torch.zeros_like(p)
                        for p in enc_p
                    ],
                    w_enc,
                )
                b_pred.step_(
                    [
                        p.grad if p.grad is not None else torch.zeros_like(p)
                        for p in pred_p
                    ],
                    w_pred,
                )

                u_pc = torch.rand(xc2.shape, generator=gen_pc, dtype=torch.float64)
                eps_pc = torch.randn(
                    chunk_size,
                    4,
                    g,
                    g,
                    shape.channels,
                    generator=gen_pc,
                    dtype=torch.float64,
                )
                run.write(
                    {
                        net.prev: {
                            "x": xc2,
                            "x_target": xt2,
                            "u": u_pc,
                            "eps": eps_pc,
                            "hidden": hid2,
                            "pred_mask": pm2,
                            "ell": ell2,
                            "mask": ones,
                            "reset": ones,
                        }
                    }
                )
                for _ in range(pa_pc.STEPS_PER_BATCH):
                    run.step(tau_pc.period)

        for p_bp, p_pc in zip(
            [*vae_p, *enc_p, *pred_p],
            [
                *vae_pc.parameters(),
                *mods_pc.encoder.parameters(),
                *mods_pc.predictor.parameters(),
            ],
            strict=True,
        ):
            torch.testing.assert_close(p_bp, p_pc, atol=1e-10, rtol=1e-9)

    def test_timescaled_ode_equivalence(self):
        c = 10.0
        dt_stack = 0.8
        tau, tau_m, tau_v = 1e5, 80.0, 300.0
        p1 = torch.tensor([1.5, -0.7], dtype=torch.float64)
        p2 = p1.clone()
        opt_scaled = pc.optim.TimeScaled(
            pc.optim.AdamW(tau=tau, tau_m=tau_m, tau_v=tau_v, weight_decay=0.01),
            scale=c,
        ).bind([p1])
        opt_direct = pc.optim.AdamW(
            tau=tau / c, tau_m=tau_m / c, tau_v=tau_v / c, weight_decay=0.01
        ).bind([p2])
        g = torch.tensor([0.3, -0.8], dtype=torch.float64)
        for _ in range(5):
            opt_scaled.step_([g], dt_stack)
            opt_direct.step_([g], dt_stack)
        torch.testing.assert_close(p1, p2, atol=1e-14, rtol=1e-14)


class TestStreamTrainAndLoad:
    @pytest.mark.parametrize("learner", ["bp", "pc-alm"])
    def test_tiny_train_and_eval_codes(self, tmp_path, learner):
        root = _small_128_videos(tmp_path)
        conf = from_dict(_small_conf())
        out = tmp_path / f"run-{learner}"
        pa_stream.train(
            conf,
            out,
            root=root,
            hires_data="dummy",
            shape=tok_vae.SHAPES["t8c8"],
            learner=learner,
            optim_kind="adamw",
            tau=1e4,
            steps=2,
            batch=2,
            advance=8,
            s_max=4,
            ckpt_step_list=[0, 2],
            log_every=1,
            vae_width=8,
            pred_width=64,
            pred_blocks=1,
            val_count=4,
            held_count=2,
            norm="hybrid",
            enc_width=64,
            enc_blocks=2,
            enc_mask_token=True,
            precision="fp32",
            compile_model=False,
        )

        meta = json.loads((out / "pa.json").read_text())
        assert meta["learner"] == learner
        assert meta["stream"]["mode"] == "causal-g2-fifo"
        assert (out / "recon" / "000000.png").is_file()
        assert (out / "recon" / "000002.png").is_file()
        ck0 = out / "ckpt" / "00000.0.pt"
        ck2 = out / "ckpt" / "00000.4.pt"
        assert ck0.is_file() and ck2.is_file()

        val_rows = [
            json.loads(line) for line in (out / "val.jsonl").read_text().splitlines()
        ]
        assert len(val_rows) == 2
        assert val_rows[-1]["stacks_seen"] == 4
        assert math.isfinite(val_rows[-1]["val_rel"])

        train_rows = [
            json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()
        ]
        assert len(train_rows) == 2

        sample = torch.randint(256, (2, 8, 3, 128, 128), dtype=torch.uint8)
        assert pa.h_fn(str(ck2), "cpu")(sample).shape == (2, 256 * 64)
        assert pa.vae_fn(str(ck2), "cpu")(sample).shape == (2, 8192)
        assert pa.h_halves(f"{ck0},{ck2}", "cpu")(sample, "left").shape == (2, 128 * 64)
        assert pa.vae_halves(str(ck2), "cpu")(sample, "left").shape == (2, 128 * 32)
