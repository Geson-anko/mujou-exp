r"""Causal online streaming VAE -> PA trainer (``plans/vae-pa-stream.md``).

Replaces i.i.d. mini-batch sampling (``Units``) and step-count cosine schedules
(``iid.lr_at``) with:

1. **Strict causal online ``G2`` sampling (``CausalG2Stream``)**: consumes a
   single continuous stream of Walking Tours stacks via
   ``exp.lib.tours.stacks.StackedTourFrames(layout="chunk", n=1)`` (default
   ``frames=8, advance=8`` -> ``0.8`` s non-overlapping stacks) through a causal
   FIFO ring buffer of length ``s_max + 1`` (6.4 s at ``s_max=8``). Never reads
   future frames past the arrival time ``t`` and clears its ring buffer
   immediately at every video cut or loop wrap (``reset``). Chunk size
   ``c = batch`` batches ``c`` consecutive stacks drawn from the exact same
   ``c=1`` causal sequence.
2. **Step-count-free time-constant optimizers (``make_stream_optimizers``)**:
   uses ``mujou.pc.optim.RMSProp`` or ``AdamW`` parameterized in stream video
   seconds, scaled per parameter by muP multipliers (``exp.lib.optim.ScaledLR``)
   and scaled in time by ``mujou.pc.optim.TimeScaled`` so ``c = 10`` steps
   ``c * dt_stack`` stream seconds per chunk while leaving the ODE time
   constants invariant.
3. **Both BP and 3-node local PC-ALM**: runs either single-step backpropagation
   (``pa.joint_terms`` + bound ``mujou.pc.optim`` optimizers; zero
   ``torch.optim``) or 3-node asynchronous ``PC-ALM`` (``pa_pc.VAEPAPC`` under
   ``mujou.run_manually``), saving the exact ``pa.py`` checkpoint and
   ``val.jsonl`` / ``recon/`` layout for direct apples-to-apples comparison on
   held-out Zurich 3-pillar and fixed-target probes.
"""

import argparse
import dataclasses
import json
import math
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujou.pc as pc
import torch
import yaml
from mujou.pc.optim import Optimizer
from torch import Tensor

import mujou
from exp.lib import ckpt
from exp.lib.optim import ScaledLR
from exp.lib.png import write_png
from exp.lib.provenance import of_diagnosis
from exp.lib.tours.stacks import StackedTourFrames, tours_root
from exp.vision import fnd_jepa, pa, pa_pc, tok_vae
from exp.vision.compose import from_dict, to_dict
from exp.vision.hi128 import hires_conf
from exp.vision.iid import NOISE_SEED
from exp.vision.jepa import PRED_WIDTH, JEPAModules
from exp.vision.jepa_iid import MASK_SEED, ckpt_steps, v16_config
from exp.vision.pa import NORMS, S_MAX, SIZE
from exp.vision.schema.run import RunConf
from exp.vision.tok_vae import SHAPES, TUBELET, Shape, TubeletVAE

__all__ = [
    "LEARNERS",
    "OPTIMS",
    "CausalG2Stream",
    "make_stream_optimizers",
    "main",
    "parse_ckpt_steps",
    "train",
]

LEARNERS: tuple[str, ...] = ("bp", "pc-alm")
OPTIMS: tuple[str, ...] = ("adamw", "rmsprop")


def _valid_tube_hw(grid: int) -> Tensor:
    lo = max(1, math.ceil(0.25 * grid * grid))
    hi = min(grid * grid - 1, math.floor(0.75 * grid * grid))
    return torch.tensor(
        [
            (h, w)
            for h in range(1, grid + 1)
            for w in range(1, grid + 1)
            if lo <= h * w <= hi
        ],
        dtype=torch.long,
    )


def _draw_tube_mask(
    valid_hw: Tensor, times: int, grid: int, gen: torch.Generator
) -> Tensor:
    """Draw a single all-time contiguous spatial rectangle ``(1, times * grid^2)``."""
    hw = valid_hw[torch.randint(len(valid_hw), (1,), generator=gen)]
    h, w = hw[:, 0], hw[:, 1]
    r0 = fnd_jepa.uniform_int(grid - h + 1, gen)
    c0 = fnd_jepa.uniform_int(grid - w + 1, gen)
    r_idx = torch.arange(grid)[None, :]
    in_r = (r_idx >= r0[:, None]) & (r_idx < (r0 + h)[:, None])
    in_c = (r_idx >= c0[:, None]) & (r_idx < (c0 + w)[:, None])
    return (
        (in_r[:, :, None] & in_c[:, None, :])[:, None, :, :]
        .expand(1, times, grid, grid)
        .reshape(1, -1)
    )


class CausalG2Stream:
    r"""Strict causal online ``G2`` stream over prepared Walking Tours data.

    Reads a single chronological stream of dense frame stacks via
    ``StackedTourFrames(layout="chunk", n=1, stride=1)`` into a bounded FIFO
    ring of ``s_max * (frames // advance) + 1`` stacks. Never accesses future
    frames past arrival and flushes the ring buffer at every video boundary or
    loop wrap.
    """

    def __init__(
        self,
        root: Path,
        *,
        held_out: str,
        frames: int = 8,
        stride: int = 1,
        advance: int = 8,
        times: int = 4,
        grid: int = 8,
        s_max: int = S_MAX,
        frame_dt: float = 0.1,
        seed: int = 0,
    ) -> None:
        if stride != 1:
            raise ValueError(f"CausalG2Stream requires stride=1, got {stride}")
        if frames < 1 or advance < 1 or frames % advance != 0:
            raise ValueError(
                f"advance ({advance}) must be positive and divide frames ({frames})"
            )
        if times < 2 or grid < 2 or s_max < 1:
            raise ValueError(
                f"CausalG2Stream requires times >= 2, grid >= 2, s_max >= 1; "
                f"got times={times}, grid={grid}, s_max={s_max}"
            )
        if not 0.0 < frame_dt < math.inf:
            raise ValueError(f"frame_dt must be finite and > 0, got {frame_dt!r}")
        self._streams = StackedTourFrames(
            root,
            n=1,
            held_out=held_out,
            frames=frames,
            stride=stride,
            advance=advance,
            layout="chunk",
        )
        max_len = max(len(r) for r in self._streams._readers)
        if max_len < frames:
            raise ValueError(
                f"no video has at least frames={frames} frames (max={max_len})"
            )
        self._frames = frames
        self._advance = advance
        self._stride_ticks = frames // advance
        self._times = times
        self._grid = grid
        self._s_max = s_max
        self._dt_stack = advance * frame_dt
        self._total_video_sec = self._streams._total * frame_dt
        self._ring: deque[Tensor] = deque(maxlen=s_max * self._stride_ticks + 1)
        self._gen = torch.Generator().manual_seed(seed)
        self._valid_hw = _valid_tube_hw(grid)
        self._seen_ticks = 0
        self._emitted_stacks = 0

    @property
    def dt_stack(self) -> float:
        """Stream duration represented by one emitted stack, in seconds."""
        return self._dt_stack

    @property
    def total_video_sec(self) -> float:
        """Total duration of one full pass over training videos, in seconds."""
        return self._total_video_sec

    @property
    def video_sec(self) -> float:
        """Cumulative stream video time elapsed so far, in seconds."""
        return self._seen_ticks * self._dt_stack

    @property
    def video_loops(self) -> float:
        """Number of full training-video loops traversed so far."""
        return self.video_sec / self._total_video_sec

    @property
    def stacks_seen(self) -> int:
        """Total valid stacks emitted by the stream."""
        return self._emitted_stacks

    def locate_last(self) -> tuple[str, int]:
        """Return ``(video_name, local_frame_idx)`` for the most recent tick."""
        k = max(0, self._seen_ticks - 1)
        return self._streams.locate(k, stream=0)

    def next_stack(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, bool, int]:
        """Advance to the next strictly valid stack and draw one causal ``G2``
        query ``(x_ctx, x_target, enc_hidden, pred_mask, ell, had_reset, kind)``
        where ``x_ctx`` and ``x_target`` have shape ``(F, 3, H, W)`` u8, masks
        ``(T*G^2,)`` bool, and ``ell`` scalar float64."""
        had_reset = False
        while True:
            x1, ready1, reset1 = self._streams.next()
            self._seen_ticks += 1
            if bool(reset1[0]):
                self._ring.clear()
                had_reset = True
            if not bool(ready1[0]):
                continue
            self._ring.append(x1[0])
            self._emitted_stacks += 1
            break

        curr = self._ring[-1]
        avail_lags = min(self._s_max, (len(self._ring) - 1) // self._stride_ticks)
        if avail_lags == 0:
            tube = _draw_tube_mask(self._valid_hw, self._times, self._grid, self._gen)
            return (
                curr,
                curr,
                tube[0],
                tube[0],
                torch.zeros((), dtype=torch.float64),
                had_reset,
                2,
            )

        kinds, deltas, ell, enc_hidden, pred_mask = pa.draw_g2_masks(
            1, self._times, self._grid, avail_lags, self._gen
        )
        kind = int(kinds[0])
        if kind == 2:
            x_ctx, x_tgt = curr, curr
        else:
            d = abs(int(deltas[0]))
            past = self._ring[-1 - d * self._stride_ticks]
            if kind == 0:
                x_ctx, x_tgt = past, curr
            else:
                x_ctx, x_tgt = curr, past
        return x_ctx, x_tgt, enc_hidden[0], pred_mask[0], ell[0], had_reset, kind

    def next_chunk(
        self, chunk_size: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Collect ``chunk_size`` consecutive stacks from ``next_stack()`` into a
        chronological batch ``(B=chunk_size, ...)`` matching ``chunk_size=1`` in
        exact sample and RNG order."""
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        xs: list[Tensor] = []
        tgts: list[Tensor] = []
        hids: list[Tensor] = []
        pmasks: list[Tensor] = []
        ells: list[Tensor] = []
        resets: list[bool] = []
        kinds: list[int] = []
        for _ in range(chunk_size):
            xc, xt, hid, pm, el, rst, knd = self.next_stack()
            xs.append(xc)
            tgts.append(xt)
            hids.append(hid)
            pmasks.append(pm)
            ells.append(el)
            resets.append(rst)
            kinds.append(knd)
        return (
            torch.stack(xs),
            torch.stack(tgts),
            torch.stack(hids),
            torch.stack(pmasks),
            torch.stack(ells),
            torch.tensor(resets, dtype=torch.bool),
            torch.tensor(kinds, dtype=torch.long),
        )

    def state_dict(self) -> dict[str, Any]:
        """Serializable state for exact resumption."""
        return {
            "streams": self._streams.state_dict(),
            "ring": list(self._ring),
            "gen": self._gen.get_state(),
            "seen_ticks": self._seen_ticks,
            "emitted_stacks": self._emitted_stacks,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore stream state from ``state_dict``."""
        self._streams.load_state_dict(state["streams"])
        self._ring.clear()
        self._ring.extend(state["ring"])
        self._gen.set_state(state["gen"])
        self._seen_ticks = int(state["seen_ticks"])
        self._emitted_stacks = int(state["emitted_stacks"])


def _scale_opt(opt: Optimizer, mult: dict[Tensor, float]) -> Optimizer:
    return ScaledLR(inner=opt, scale=mult) if mult else opt


def make_stream_optimizers(
    vae: TubeletVAE,
    mods: JEPAModules,
    conf: RunConf,
    *,
    optim_kind: str,
    tau: float,
    pa_tau: float | None = None,
    tau_m: float = 80.0,
    tau_v: float = 300.0,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    time_scale: float = 1.0,
    enc_width: int | None = None,
) -> dict[str, Optimizer]:
    """Build step-count-free ``mujou.pc.optim`` optimizers for ``vae``,
    ``pa_enc``, and ``pa_pred``, with muP scaling via ``ScaledLR`` and stream
    chunk time scaling via ``pc.optim.TimeScaled``.

    Raises:
        ValueError: Unknown ``optim_kind`` or invalid positive constants.
    """
    if optim_kind not in OPTIMS:
        raise ValueError(f"optim must be one of {list(OPTIMS)}, not {optim_kind!r}")
    if not 0.0 < time_scale < math.inf:
        raise ValueError(f"time_scale must be finite and > 0, got {time_scale!r}")
    tau_pa = tau if pa_tau is None else pa_tau

    def _base(t_val: float) -> Optimizer:
        if optim_kind == "rmsprop":
            return pc.optim.RMSProp(tau=t_val, tau_v=tau_v, eps=eps)
        return pc.optim.AdamW(
            tau=t_val,
            tau_m=tau_m,
            tau_v=tau_v,
            eps=eps,
            weight_decay=weight_decay,
        )

    width = pa.encoder_width(mods, enc_width)
    mult = pa.mup_mults(mods, width) if conf.model.param == "mup" else {}
    enc_mult: dict[Tensor, float] = {
        p: mult[p] for p in mods.encoder.parameters() if p in mult
    }
    pred_mult: dict[Tensor, float] = {
        p: mult[p] for p in mods.predictor.parameters() if p in mult
    }
    if enc_mult and len(enc_mult) != sum(1 for _ in mods.encoder.parameters()):
        missing = [
            tuple(p.shape) for p in mods.encoder.parameters() if p not in enc_mult
        ]
        raise ValueError(f"missing muP multipliers for encoder params: {missing}")
    if pred_mult and len(pred_mult) != sum(1 for _ in mods.predictor.parameters()):
        missing = [
            tuple(p.shape) for p in mods.predictor.parameters() if p not in pred_mult
        ]
        raise ValueError(f"missing muP multipliers for predictor params: {missing}")

    vae_opt: Optimizer = _base(tau)
    enc_opt: Optimizer = _scale_opt(_base(tau_pa), enc_mult)
    pred_opt: Optimizer = _scale_opt(_base(tau_pa), pred_mult)
    if time_scale != 1.0:
        vae_opt = pc.optim.TimeScaled(vae_opt, scale=time_scale)
        enc_opt = pc.optim.TimeScaled(enc_opt, scale=time_scale)
        pred_opt = pc.optim.TimeScaled(pred_opt, scale=time_scale)
    return {"vae": vae_opt, "pa_enc": enc_opt, "pa_pred": pred_opt}


def parse_ckpt_steps(raw: str | None, steps: int) -> list[int]:
    """Parse optional comma-separated checkpoint steps or fall back to
    ``jepa_iid.ckpt_steps(steps)`` (always including ``steps``)."""
    if raw is None or not raw.strip():
        return ckpt_steps(steps)
    out = sorted({int(tok.strip()) for tok in raw.split(",") if tok.strip()})
    if any(s < 0 or s > steps for s in out):
        raise ValueError(f"ckpt steps must lie in [0, {steps}], got {out}")
    if steps not in out:
        out.append(steps)
    return out


def _grad_norm(params: Sequence[Tensor]) -> Tensor:
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.zeros(())
    sq = sum(
        (g.detach().float().square().sum() for g in grads),
        torch.zeros((), device=grads[0].device),
    )
    return sq.sqrt()


def train(
    conf: RunConf,
    out: Path,
    *,
    root: Path,
    hires_data: str,
    shape: Shape,
    learner: str = "bp",
    optim_kind: str = "adamw",
    tau: float = 1e5,
    pa_tau: float | None = None,
    tau_m: float = 80.0,
    tau_v: float = 300.0,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    steps: int = 6000,
    batch: int = 10,
    advance: int = 8,
    s_max: int = S_MAX,
    ckpt_step_list: Sequence[int] | None = None,
    log_every: int = 100,
    vae_width: int = tok_vae.WIDTH,
    pred_width: int = 256,
    pred_blocks: int = 1,
    val_count: int | None = None,
    held_count: int | None = None,
    checkpoint_blocks: bool = False,
    vis_weight: float = 0.0,
    pullback: bool = False,
    causal: bool = False,
    layer_scale: float | None = None,
    final_ln: bool = True,
    beta: float = 1.0,
    norm: str = "hybrid",
    enc_width: int | None = 512,
    enc_blocks: int | None = 8,
    enc_mask_token: bool = True,
    precision: str = "bf16",
    compile_model: bool = True,
) -> None:
    """Train joint VAE -> PA ``G2`` from a single strictly causal Walking Tours
    stream using time-constant optimizers (no step schedules, no replay buffer)
    via either backpropagation (``learner='bp'``) or 3-node local PC-ALM
    (``learner='pc-alm'``).
    """
    from exp.vision.fnd_val import HELD_COUNT, VAL_COUNT

    if learner not in LEARNERS:
        raise ValueError(f"learner must be one of {list(LEARNERS)}, not {learner!r}")
    if optim_kind not in OPTIMS:
        raise ValueError(f"optim must be one of {list(OPTIMS)}, not {optim_kind!r}")
    if norm not in NORMS:
        raise ValueError(f"norm is one of {list(NORMS)}, not {norm!r}")
    if not (0.0 <= beta < math.inf):
        raise ValueError(f"beta must be finite and >= 0, got {beta!r}")
    if enc_blocks is not None and enc_blocks < 1:
        raise ValueError(f"enc_blocks must be >= 1, got {enc_blocks}")
    if batch < 1:
        raise ValueError(f"batch must be >= 1, got {batch}")

    conf = pa.resolve_conf(conf, enc_width)
    # Record chunk layout on DataConf for full config provenance consistency.
    conf = dataclasses.replace(
        conf, data=dataclasses.replace(conf.data, streams=batch, layout="chunk")
    )
    dev = torch.device(conf.device)
    t, m = conf.data.tours, conf.model
    times, grid = t.frames // fnd_jepa.TUBELET, t.size // m.patch
    total_blocks = 4 * m.blocks if enc_blocks is None else enc_blocks
    heads, seed = m.head_count, conf.seed
    stamps = (
        sorted(set(ckpt_step_list) | {steps})
        if ckpt_step_list is not None
        else ckpt_steps(steps)
    )
    arm = "G2"
    scaled = True
    data = hires_conf(to_dict(conf), hires_data, conf.device)
    val = pa.pa_val(
        root,
        data,
        arm,
        times=times,
        grid=grid,
        count=VAL_COUNT if val_count is None else val_count,
        held=HELD_COUNT if held_count is None else held_count,
        s_max=s_max,
    )
    pics = val.held[
        torch.linspace(0, len(val.held) - 1, pa.PICTURE_STACKS).round().long()
    ]
    stream = CausalG2Stream(
        root,
        held_out=t.held_out,
        frames=t.frames,
        stride=t.stride,
        advance=advance,
        times=times,
        grid=grid,
        s_max=s_max,
        frame_dt=conf.time.frame,
        seed=seed + MASK_SEED,
    )
    tau_pc = pa_pc.default_tau()
    learn_interval = pa_pc.STEPS_PER_BATCH * tau_pc.period
    time_scale = (
        float(batch)
        if learner == "bp"
        else float(batch) * (stream.dt_stack / learn_interval)
    )

    settings: dict[str, Any] = {
        "learner": learner,
        "stream": {
            "mode": "causal-g2-fifo",
            "chunk_size": batch,
            "advance": advance,
            "dt_stack": stream.dt_stack,
            "dt_chunk": batch * stream.dt_stack,
            "s_max": s_max,
            "total_video_sec": stream.total_video_sec,
            "optim": optim_kind,
            "tau": tau,
            "pa_tau": tau if pa_tau is None else pa_tau,
            "tau_m": tau_m if optim_kind == "adamw" else None,
            "tau_v": tau_v,
            "eps": eps,
            "weight_decay": weight_decay if optim_kind == "adamw" else 0.0,
            "time_scale": time_scale,
        },
        "vae": {"shape": dataclasses.asdict(shape), "width": vae_width},
        "hires_data": hires_data,
        "size": SIZE,
        "arm": arm,
        "times": times,
        "grid": grid,
        "token_dim": pa.TOKEN_DIM,
        "predictor": {"width": pred_width, "blocks": pred_blocks},
        "s_max": s_max,
        "vis_weight": vis_weight,
        "pullback": pullback,
        "causal": causal,
        "layer_scale": layer_scale,
        "final_ln": final_ln,
        "linear_pred": False,
        "beta": beta,
        "norm": norm,
        "enc_width": m.width,
        "enc_blocks": total_blocks,
        "enc_mask_token": enc_mask_token,
        "precision": precision,
        "compile": compile_model,
        "steps": steps,
        "batch": batch,
        "ckpt_steps": stamps,
        "checkpoint_blocks": checkpoint_blocks,
        "determinism": pa.configure_precision(conf.device, precision),
    }
    if learner == "pc-alm":
        settings["hops"] = pa_pc.HOPS
        settings["steps_per_batch"] = pa_pc.STEPS_PER_BATCH
        settings["tau"] = {
            "h": tau_pc.h,
            "lam": tau_pc.lam,
            "r": tau_pc.r,
            "period": tau_pc.period,
        }
        settings["learn_interval"] = learn_interval
    prov = of_diagnosis({})
    settings["provenance"] = {k: v for k, v in prov.items() if k != "settings"}

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(to_dict(conf), sort_keys=False))
    (out / "pa.json").write_text(json.dumps(settings, indent=1))

    vae = tok_vae.build(shape, seed=seed, device=conf.device, width=vae_width)
    mods = pa.build(
        conf,
        seed=seed,
        pred_width=pred_width,
        pred_blocks=pred_blocks,
        layer_scale=layer_scale,
        linear_pred=False,
        norm=norm,
        enc_width=m.width,
        enc_blocks=total_blocks,
        enc_mask_token=enc_mask_token,
    )
    opts = make_stream_optimizers(
        vae,
        mods,
        conf,
        optim_kind=optim_kind,
        tau=tau,
        pa_tau=pa_tau,
        tau_m=tau_m,
        tau_v=tau_v,
        eps=eps,
        weight_decay=weight_decay,
        time_scale=time_scale,
        enc_width=m.width,
    )

    noise = torch.Generator(device=dev).manual_seed(seed + NOISE_SEED)
    g = SIZE // shape.patch
    start = time.monotonic()
    val_log = (out / "val.jsonl").open("w")
    log = (out / "train.jsonl").open("w")
    (out / "recon").mkdir(exist_ok=True)

    def save(step: int) -> None:
        frame = step * batch
        ckpt.save_eval(
            out,
            program="pa_stream",
            group="stream",
            t=round(frame * conf.time.frame, 6),
            frame=frame,
            modules={"vae": vae, **mods.modules()},
        )
        row = pa.val_rows(
            vae,
            mods,
            val,
            heads=heads,
            times=times,
            scaled=scaled,
            pullback=pullback,
            causal=causal,
            final_ln=final_ln,
            beta=beta,
            precision=precision,
        )
        val_log.write(
            json.dumps(
                {
                    "step": step,
                    "stacks_seen": stream.stacks_seen,
                    "video_sec": round(stream.video_sec, 3),
                    "video_loops": round(stream.video_loops, 6),
                    **row,
                    "sec": time.monotonic() - start,
                }
            )
            + "\n"
        )
        val_log.flush()
        write_png(out / "recon" / f"{step:06d}.png", tok_vae.picture(vae, pics))

    keys = ("loss", "elbo", "pa", "nll", "kl", "sq", "hidden")
    acc = torch.zeros(len(keys), dtype=torch.float64)
    kind_sum = torch.zeros(3, dtype=torch.float64)
    kind_cnt = torch.zeros(3, dtype=torch.float64)
    n, cuts = 0, 0
    if learner == "bp":
        vae_params = [p for p in vae.parameters() if p.requires_grad]
        enc_params = [p for p in mods.encoder.parameters() if p.requires_grad]
        pred_params = [p for p in mods.predictor.parameters() if p.requires_grad]
        all_params = [*vae_params, *enc_params, *pred_params]
        b_vae = opts["vae"].bind(vae_params)
        b_enc = opts["pa_enc"].bind(enc_params)
        b_pred = opts["pa_pred"].bind(pred_params)
        step_terms: Any = (
            torch.compile(pa.joint_terms) if compile_model else pa.joint_terms
        )
        g_vae_acc, g_pa_acc = 0.0, 0.0
        for step in range(steps):
            if step in stamps:
                save(step)
            x, x_tgt, hid, pmask, ell, resets, kinds = stream.next_chunk(batch)
            cuts += int(resets.sum())
            x_dev = x.to(dev, non_blocking=True)
            x_tgt_dev = x_tgt.to(dev, non_blocking=True)
            hid_dev = hid.to(dev)
            pmask_dev = pmask.to(dev)
            ell_dev = ell.to(dev)
            u = torch.rand(
                x_dev.shape, generator=noise, device=dev, dtype=vae.log_sigma.dtype
            )
            eps_n = torch.randn(
                len(x_dev),
                t.frames // TUBELET,
                g,
                g,
                shape.channels,
                generator=noise,
                device=dev,
                dtype=vae.log_sigma.dtype,
            )
            for p in all_params:
                p.grad = None
            terms = step_terms(
                vae,
                mods,
                x_dev,
                u,
                eps_n,
                hid_dev,
                heads=heads,
                times=times,
                ell=ell_dev,
                vis_weight=vis_weight,
                pullback=pullback,
                causal=causal,
                final_ln=final_ln,
                x_target=x_tgt_dev,
                pred_mask=pmask_dev,
                again=checkpoint_blocks,
                beta=beta,
                precision=precision,
            )
            terms["loss"].backward()
            g_vae_acc += float(_grad_norm(vae_params))
            g_pa_acc += float(_grad_norm([*enc_params, *pred_params]))
            b_vae.step_(
                [
                    p.grad if p.grad is not None else torch.zeros_like(p)
                    for p in vae_params
                ],
                stream.dt_stack,
            )
            b_enc.step_(
                [
                    p.grad if p.grad is not None else torch.zeros_like(p)
                    for p in enc_params
                ],
                stream.dt_stack,
            )
            b_pred.step_(
                [
                    p.grad if p.grad is not None else torch.zeros_like(p)
                    for p in pred_params
                ],
                stream.dt_stack,
            )
            per_cpu = terms["per"].detach().double().cpu()
            for k_idx in range(3):
                m_k = kinds == k_idx
                if bool(m_k.any()):
                    kind_sum[k_idx] += per_cpu[m_k].sum()
                    kind_cnt[k_idx] += int(m_k.sum())
            row_vals = [
                float(terms["loss"].detach()),
                float(terms["elbo"].detach()),
                float(terms["pa"].detach()),
                float(terms["nll"].detach()),
                float(terms["kl"].detach()),
                float(terms["sq"].detach()),
                float(hid.float().mean()),
            ]
            acc += torch.tensor(row_vals, dtype=torch.float64)
            n += 1
            if (step + 1) % log_every == 0 or step + 1 == steps:
                means = (acc / n).tolist()
                if not all(map(math.isfinite, means)):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                rec: dict[str, Any] = {
                    "step": step + 1,
                    "stacks_seen": stream.stacks_seen,
                    "video_sec": round(stream.video_sec, 3),
                    "video_loops": round(stream.video_loops, 6),
                    "cuts": cuts,
                    **dict(zip(keys, means, strict=True)),
                    "grad_vae": g_vae_acc / n,
                    "grad_pa": g_pa_acc / n,
                    "pa_fut": (
                        float(kind_sum[0] / kind_cnt[0]) if kind_cnt[0] > 0 else None
                    ),
                    "pa_past": (
                        float(kind_sum[1] / kind_cnt[1]) if kind_cnt[1] > 0 else None
                    ),
                    "pa_tube": (
                        float(kind_sum[2] / kind_cnt[2]) if kind_cnt[2] > 0 else None
                    ),
                    "log_sigma": float(vae.log_sigma.detach()),
                    "sec": time.monotonic() - start,
                }
                if dev.type == "cuda":
                    rec["max_mem"] = torch.cuda.max_memory_allocated(dev) / 2**30
                log.write(json.dumps(rec) + "\n")
                log.flush()
                acc.zero_()
                kind_sum.zero_()
                kind_cnt.zero_()
                n, cuts, g_vae_acc, g_pa_acc = 0, 0, 0.0, 0.0
    else:
        net = pa_pc.VAEPAPC(
            vae,
            mods,
            batch=batch,
            frames=t.frames,
            size=SIZE,
            heads=heads,
            times=times,
            tau=tau_pc,
            optimizers=opts,
            learn_interval=learn_interval,
            pullback=pullback,
            causal=causal,
            final_ln=final_ln,
            scaled=scaled,
            vis_weight=vis_weight,
            lookahead=False,
            two_stack=True,
            checkpoint_blocks=checkpoint_blocks,
            beta=beta,
            amp_bf16=precision == "bf16",
            compile_model=compile_model,
            device=conf.device,
        )
        ones = torch.ones(batch, dtype=torch.bool, device=dev)
        with mujou.run_manually(net) as run:
            run.step(tau_pc.period)
            for step in range(steps):
                if step in stamps:
                    save(step)
                x, x_tgt, hid, pmask, ell, resets, kinds = stream.next_chunk(batch)
                cuts += int(resets.sum())
                x_dev = x.to(dev, non_blocking=True)
                x_tgt_dev = x_tgt.to(dev, non_blocking=True)
                hid_dev = hid.to(dev)
                pmask_dev = pmask.to(dev)
                ell_dev = ell.to(dev)
                u = torch.rand(
                    x_dev.shape, generator=noise, device=dev, dtype=vae.log_sigma.dtype
                )
                eps_n = torch.randn(
                    len(x_dev),
                    t.frames // TUBELET,
                    g,
                    g,
                    shape.channels,
                    generator=noise,
                    device=dev,
                    dtype=vae.log_sigma.dtype,
                )
                run.write(
                    {
                        net.prev: {
                            "x": x_dev,
                            "x_target": x_tgt_dev,
                            "u": u,
                            "eps": eps_n,
                            "hidden": hid_dev,
                            "pred_mask": pmask_dev,
                            "ell": ell_dev,
                            "mask": ones,
                            "reset": ones,
                        }
                    }
                )
                for _ in range(pa_pc.STEPS_PER_BATCH):
                    run.step(tau_pc.period)
                vs = run.read(net.vae_stats)
                ps = run.read(net.pa_stats)
                elbo_v, pa_v = float(vs["elbo"]), float(ps["loss"])
                if batch == 1:
                    k_idx = int(kinds[0])
                    kind_sum[k_idx] += pa_v
                    kind_cnt[k_idx] += 1
                row_vals = [
                    elbo_v + pa_v,
                    elbo_v,
                    pa_v,
                    float(vs["nll"]),
                    float(vs["kl"]),
                    float(vs["sq"]),
                    float(hid.float().mean()),
                ]
                acc += torch.tensor(row_vals, dtype=torch.float64)
                n += 1
                if (step + 1) % log_every == 0 or step + 1 == steps:
                    means = (acc / n).tolist()
                    if not all(map(math.isfinite, means)):
                        raise FloatingPointError(f"non-finite loss at step {step}")
                    rec = {
                        "step": step + 1,
                        "stacks_seen": stream.stacks_seen,
                        "video_sec": round(stream.video_sec, 3),
                        "video_loops": round(stream.video_loops, 6),
                        "cuts": cuts,
                        **dict(zip(keys, means, strict=True)),
                        "pa_fut": (
                            float(kind_sum[0] / kind_cnt[0])
                            if kind_cnt[0] > 0
                            else None
                        ),
                        "pa_past": (
                            float(kind_sum[1] / kind_cnt[1])
                            if kind_cnt[1] > 0
                            else None
                        ),
                        "pa_tube": (
                            float(kind_sum[2] / kind_cnt[2])
                            if kind_cnt[2] > 0
                            else None
                        ),
                        "log_sigma": float(vae.log_sigma.detach()),
                        "sec": time.monotonic() - start,
                    }
                    if dev.type == "cuda":
                        rec["max_mem"] = torch.cuda.max_memory_allocated(dev) / 2**30
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    acc.zero_()
                    kind_sum.zero_()
                    kind_cnt.zero_()
                    n, cuts = 0, 0

    save(steps)
    log.close()
    val_log.close()


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entrypoint for causal online stream VAE -> PA training."""
    ap = argparse.ArgumentParser(prog="python -m exp.vision.pa_stream")
    ap.add_argument("--hires-data", required=True)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--shape", choices=list(SHAPES), default="t8c8")
    ap.add_argument("--arm", choices=["G2"], default="G2")
    ap.add_argument("--learner", choices=LEARNERS, default="bp")
    ap.add_argument("--optim", choices=OPTIMS, default="adamw")
    ap.add_argument("--tau", type=float, default=1e5)
    ap.add_argument("--pa-tau", type=float)
    ap.add_argument("--tau-m", type=float, default=80.0)
    ap.add_argument("--tau-v", type=float, default=300.0)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--advance", type=int, default=8)
    ap.add_argument("--s-max", type=int, default=S_MAX)
    ap.add_argument("--ckpt-steps", type=str)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--vae-width", type=int, default=tok_vae.WIDTH)
    ap.add_argument("--pred-width", type=int, default=PRED_WIDTH)
    ap.add_argument("--pred-blocks", type=int, default=1)
    ap.add_argument("--vis-weight", type=float, default=0.0)
    ap.add_argument("--pullback", action="store_true")
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--layer-scale", type=float)
    ap.add_argument("--no-final-ln", action="store_true")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--norm", choices=NORMS, default="hybrid")
    ap.add_argument("--enc-width", type=int, default=512)
    ap.add_argument("--enc-blocks", type=int, default=8)
    ap.add_argument("--enc-mask-token", action="store_true")
    ap.add_argument("--precision", choices=pa.PRECISIONS, default="bf16")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--patch", type=int, default=pa.PATCH)
    ap.add_argument("--val-count", type=int)
    ap.add_argument("--held-count", type=int)
    ap.add_argument("--checkpoint-blocks", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    d = v16_config() if a.config is None else yaml.safe_load(a.config.read_text())
    d["device"] = a.device
    d["model"]["patch"] = a.patch
    d["seed"] = a.seed
    train(
        from_dict(d),
        a.out,
        root=a.root or tours_root(a.hires_data),
        hires_data=a.hires_data,
        shape=SHAPES[a.shape],
        learner=a.learner,
        optim_kind=a.optim,
        tau=a.tau,
        pa_tau=a.pa_tau,
        tau_m=a.tau_m,
        tau_v=a.tau_v,
        eps=a.eps,
        weight_decay=a.weight_decay,
        steps=a.steps,
        batch=a.batch,
        advance=a.advance,
        s_max=a.s_max,
        ckpt_step_list=parse_ckpt_steps(a.ckpt_steps, a.steps),
        log_every=a.log_every,
        vae_width=a.vae_width,
        pred_width=a.pred_width,
        pred_blocks=a.pred_blocks,
        val_count=a.val_count,
        held_count=a.held_count,
        checkpoint_blocks=a.checkpoint_blocks,
        vis_weight=a.vis_weight,
        pullback=a.pullback,
        causal=a.causal,
        layer_scale=a.layer_scale,
        final_ln=not a.no_final_ln,
        beta=a.beta,
        norm=a.norm,
        enc_width=a.enc_width,
        enc_blocks=a.enc_blocks,
        enc_mask_token=a.enc_mask_token,
        precision=a.precision,
        compile_model=a.compile,
    )
    return a.out


if __name__ == "__main__":
    main()
