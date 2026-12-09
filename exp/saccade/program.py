"""``saccade`` program implementation driving ``bp_chunk_step`` or 5-node
local ``SaccadePC`` (``mujou.run_manually``) over ``CausalSaccadeStream``.

Never imports ``exp.vision`` or ``torch.optim``.
"""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mujou.pc as pc
import torch
from mujou.pc.optim import BoundOptimizer
from torch import Tensor, nn

import mujou
from exp.lib.png import write_png
from exp.saccade.data import (
    SyntheticVideoSource,
    VideoFrameSource,
    div2k_data_root,
    lsdir_data_root,
    open_video_source,
    tours_data_root,
    train_videos,
)
from exp.saccade.eval import (
    SaccadeModels,
    ZurichEvalSet,
    build_models,
    evaluate_checkpoint,
)
from exp.saccade.fovea import action_to_focus, focus_resize_multi
from exp.saccade.optim import make_optimizers
from exp.saccade.pa import PA_GRID, draw_spatial_rect_masks
from exp.saccade.pc_net import (
    STEPS_PER_BATCH,
    BPState,
    SaccadePC,
    bp_chunk_step,
    chunk_to_sample,
)
from exp.saccade.pretrain import load_pretrained_vae_pa
from exp.saccade.runner import Schedule, every
from exp.saccade.schema import SaccadeConf
from exp.saccade.stream import BatchedStaticSaccadeStream, CausalSaccadeStream
from exp.saccade.vae import picture as vae_picture

__all__ = [
    "NOISE_SEED",
    "PROGRAM",
    "SaccadeBuilt",
    "SaccadeProgram",
    "schedule_of",
]

NOISE_SEED = 13


def schedule_of(conf: SaccadeConf) -> Schedule:
    """Build ``runner.Schedule`` in chunk units from ``SaccadeConf``."""
    advance_dt = conf.data.batch_size * conf.data.chunk_size * conf.time.frame
    m, ctl = conf.measure, conf.ctl
    ckpt_at = (
        tuple(round(t / advance_dt) for t in m.ckpt_times)
        if m.ckpt_every == 0.0
        else ()
    )
    return Schedule(
        units=round(m.duration / advance_dt),
        unit="step",
        seconds=advance_dt,
        log=every(ctl.log_every, advance_dt),
        evaluate=every(m.every, advance_dt),
        ckpt=every(m.ckpt_every, advance_dt),
        ckpt_at=ckpt_at,
        viz=every(ctl.viz_every, advance_dt),
        resume=every(ctl.resume_every, advance_dt),
        test=ctl.eval_test,
    )


def _resolve_sources(
    conf: SaccadeConf,
) -> tuple[list[tuple[str, VideoFrameSource]], VideoFrameSource]:
    d = conf.data
    if d.source == "synthetic":
        tr: list[tuple[str, VideoFrameSource]] = [
            (
                f"syn_{i}",
                SyntheticVideoSource(
                    d.synthetic_frames,
                    height=d.src_height,
                    width=d.src_width,
                    seed=conf.seed + 100 + i,
                ),
            )
            for i in range(d.synthetic_videos)
        ]
        ev: VideoFrameSource = SyntheticVideoSource(
            d.synthetic_eval_frames,
            height=d.src_height,
            width=d.src_width,
            seed=conf.seed + 999,
        )
        return tr, ev
    if d.source == "div2k":
        root = div2k_data_root(d.div2k.data_version)
        return [
            (d.div2k.train_split, open_video_source(root, d.div2k.train_split))
        ], open_video_source(root, d.div2k.valid_split)
    if d.source == "lsdir":
        root = lsdir_data_root(d.lsdir.data_version)
        return [
            (d.lsdir.train_split, open_video_source(root, d.lsdir.train_split))
        ], open_video_source(root, d.lsdir.valid_split)
    root = tours_data_root(d.tours.data_version)
    held = d.tours.held_out
    tr_names = train_videos(root, held_out=held)
    return [(n, open_video_source(root, n)) for n in tr_names], open_video_source(
        root, held
    )


class SaccadeBuilt:
    """Live ``exp/saccade`` training & evaluation run built from ``SaccadeConf``."""

    def __init__(
        self,
        conf: SaccadeConf,
        run_dir: Path,
        resume: Mapping[str, Any] | None,
        *,
        train_sources: Sequence[tuple[str, VideoFrameSource]] | None = None,
        eval_source: VideoFrameSource | None = None,
    ) -> None:
        self.conf = conf
        self._run_dir = run_dir
        self._dev = torch.device(conf.device)
        self._chunk_len = conf.data.chunk_size
        self._batch_size = conf.data.batch_size
        self._glimpse_micro_batch = conf.data.glimpse_micro_batch
        self._batched = conf.data.batch_size > 1 or conf.data.gpu_fovea
        self._dt_step = conf.time.frame
        self._beta = conf.model.beta
        self._precision = conf.model.precision
        self._learner = conf.model.learner
        self._schedule = schedule_of(conf)

        if train_sources is None or eval_source is None:
            tr_resolved, ev_resolved = _resolve_sources(conf)
            tr_sources = (
                list(tr_resolved) if train_sources is None else list(train_sources)
            )
            ev_source = ev_resolved if eval_source is None else eval_source
        else:
            tr_sources = list(train_sources)
            ev_source = eval_source

        self._train_sources = [src for _, src in tr_sources]
        self._eval_source = ev_source
        self.stream: CausalSaccadeStream | None
        self.batch_stream: BatchedStaticSaccadeStream | None
        self._gpu_frames_f: Tensor | None = None
        if self._batched:
            self.stream = None
            self.batch_stream = BatchedStaticSaccadeStream(
                tr_sources,
                policy=conf.data.policy,
                batch_size=self._batch_size,
                static_steps=conf.data.static_steps,
                s_max=conf.data.s_max,
                frame_dt=conf.time.frame,
                src_size=(conf.data.src_width, conf.data.src_height),
                out_size=(conf.data.out_size, conf.data.out_size),
                retention_radius=conf.data.retention_radius,
                cutoff_radius=conf.data.cutoff_radius,
                lag_sampling=conf.data.lag_sampling,
                shuffle=conf.data.shuffle,
                policy_seed=conf.seed,
                query_seed=conf.seed + 1,
                shuffle_seed=conf.seed,
            )
        else:
            self.batch_stream = None
            self.stream = CausalSaccadeStream(
                tr_sources,
                policy=conf.data.policy,
                static_steps=conf.data.static_steps,
                s_max=conf.data.s_max,
                frame_dt=conf.time.frame,
                src_size=(conf.data.src_width, conf.data.src_height),
                out_size=(conf.data.out_size, conf.data.out_size),
                retention_radius=conf.data.retention_radius,
                cutoff_radius=conf.data.cutoff_radius,
                lag_sampling=conf.data.lag_sampling,
                policy_seed=conf.seed,
                query_seed=conf.seed + 1,
            )
        self.models: SaccadeModels = build_models(conf)
        if resume is None and conf.model.init_vae_pa_from is not None:
            load_pretrained_vae_pa(
                conf.model.init_vae_pa_from,
                vae=self.models.vae,
                pa_encoder=self.models.pa_encoder,
                pa_predictor=self.models.pa_predictor,
                conf=conf,
                map_location=self._dev,
            )
        if conf.model.freeze_vae_pa:
            for mod in (
                self.models.vae,
                self.models.pa_encoder,
                self.models.pa_predictor,
            ):
                if mod is not None:
                    mod.eval()
                    for p in mod.parameters():
                        p.requires_grad_(False)
        if self._dev.type == "cuda" and torch.are_deterministic_algorithms_enabled():
            setattr(torch.utils.deterministic, "fill_uninitialized_memory", False)
        self._eval_set = ZurichEvalSet.from_conf(conf, ev_source)

        self._noise_gen = torch.Generator().manual_seed(conf.seed + NOISE_SEED)
        # Running sums for log(): [elbo, nll, kl, sq, pa_loss, wm_loss*n_valid, n_valid, chunks]
        self._acc = torch.zeros(8, dtype=torch.float64, device=self._dev)
        self._last_obs: Tensor | None = None

        self._net: SaccadePC | None = None
        self._run: mujou.ManualRun | None = None
        self._bp_state: BPState | None = None
        self._bp_opts: dict[str, BoundOptimizer] = {}

        if self._learner == "pc-alm":
            tau = pc.TimeConstants(h=conf.time.h, lam=conf.time.lam, r=conf.time.r)
            li = conf.time.learn_interval
            time_scale = float(self._chunk_len) * (self._dt_step / li)
            opts = make_optimizers(
                vae=self.models.vae,
                pa_encoder=self.models.pa_encoder,
                pa_predictor=self.models.pa_predictor,
                world_model=self.models.world_model,
                action_predictor=self.models.action_predictor,
                kind=conf.optim.kind,
                tau=conf.optim.tau,
                vae_tau=conf.optim.vae_tau,
                pa_tau=conf.optim.pa_tau,
                wm_tau=conf.optim.wm_tau,
                vae_warmup_s=conf.optim.vae_warmup_s,
                pa_warmup_s=conf.optim.pa_warmup_s,
                tau_m=conf.optim.tau_m,
                tau_v=conf.optim.tau_v,
                eps=conf.optim.eps,
                weight_decay=conf.optim.weight_decay,
                time_scale=time_scale,
                param=conf.model.param,
            )
            self._net = SaccadePC(
                self.models.vae,
                self.models.pa_encoder,
                self.models.pa_predictor,
                self.models.world_model,
                self.models.action_predictor,
                chunk_size=self._chunk_len,
                tau=tau,
                optimizers=opts,
                learn_interval=li,
                size=conf.data.out_size,
                s_max=conf.data.s_max,
                beta=conf.model.beta,
                use_trace=conf.model.use_trace,
                precision=conf.model.precision,
                compile_model=conf.model.compile_model,
                device=conf.device,
            )
            mujou_state = None if resume is None else resume["mujou"]
            self._run = mujou.run_manually(self._net, state=mujou_state)
            if resume is None:
                self._net.warmup(self._run)
        else:
            opts_cfg = make_optimizers(
                vae=self.models.vae,
                pa_encoder=self.models.pa_encoder,
                pa_predictor=self.models.pa_predictor,
                world_model=self.models.world_model,
                action_predictor=self.models.action_predictor,
                kind=conf.optim.kind,
                tau=conf.optim.tau,
                vae_tau=conf.optim.vae_tau,
                pa_tau=conf.optim.pa_tau,
                wm_tau=conf.optim.wm_tau,
                vae_warmup_s=conf.optim.vae_warmup_s,
                pa_warmup_s=conf.optim.pa_warmup_s,
                tau_m=conf.optim.tau_m,
                tau_v=conf.optim.tau_v,
                eps=conf.optim.eps,
                weight_decay=conf.optim.weight_decay,
                time_scale=float(self._batch_size * self._chunk_len),
                param=conf.model.param,
            )
            for name, mod in self.models.modules().items():
                params = [p for p in mod.parameters() if p.requires_grad]
                self._bp_opts[name] = opts_cfg[name].bind(params)
            self._bp_state = BPState.init(
                self.models.world_model,
                s_max=conf.data.s_max,
                use_trace=conf.model.use_trace,
                batch_size=self._batch_size,
                dtype=self.models.vae.log_sigma.dtype,
                device=conf.device,
            )

        if resume is not None:
            h = resume["host"]
            if self._batched:
                assert self.batch_stream is not None
                self.batch_stream.load_state_dict(h["batch_stream"])
            else:
                assert self.stream is not None
                self.stream.load_state_dict(h["stream"])
            self._noise_gen.set_state(h["noise_gen"])
            self._acc.copy_(h["acc"].to(device=self._dev, dtype=torch.float64))
            self._last_obs = h["last_obs"]
            if self._learner == "bp":
                assert self._bp_state is not None
                for name, mod in self.models.modules().items():
                    mod.load_state_dict(h["modules"][name])
                for name, opt in self._bp_opts.items():
                    opt.load_state_dict(h["bp_opts"][name])
                self._bp_state.load_state_dict(h["bp_state"])

    @property
    def schedule(self) -> Schedule:
        return self._schedule

    def advance(self) -> None:
        dt = self.models.vae.log_sigma.dtype
        out_sz = self.conf.data.out_size
        vae_grid = out_sz // self.conf.model.vae_patch
        vae_ch = self.conf.model.vae_channels
        if self._batched:
            assert self.batch_stream is not None
            raw = self.batch_stream.next_batch_raw(self._chunk_len)
            if self._gpu_frames_f is None:
                self._gpu_frames_f = (
                    raw.frames_u8.to(device=self._dev, non_blocking=True)
                    .float()
                    .div_(255.0)
                )
            elif bool(raw.frame_changed.any()):
                changed = raw.frame_changed
                self._gpu_frames_f[changed] = (
                    raw.frames_u8[changed]
                    .to(device=self._dev, non_blocking=True)
                    .float()
                    .div_(255.0)
                )
            act_f = raw.action.to(device=self._dev, dtype=torch.float32)
            focus = action_to_focus(
                act_f, (self.conf.data.src_width, self.conf.data.src_height)
            )
            warped = focus_resize_multi(
                self._gpu_frames_f,
                focus,
                retention_radius=self.conf.data.retention_radius,
                cutoff_radius=self.conf.data.cutoff_radius,
                out_size=(out_sz, out_sz),
                decay_rate=None,
            )
            obs_u8 = (warped * 255.0).round().clamp(0, 255).to(torch.uint8).contiguous()
            if self.conf.model.freeze_vae_pa and self._learner == "bp":
                # Frozen BP skips VAE ELBO and PA masked prediction; avoid generating
                # unused 50M-element CPU noise and shipping it across PCIe every step.
                u = torch.empty((0,), dtype=dt, device=self._dev)
                eps = torch.empty((0,), dtype=dt, device=self._dev)
                pa_hidden = torch.empty((0,), dtype=torch.bool, device=self._dev)
            else:
                u = torch.rand(obs_u8.shape, generator=self._noise_gen, dtype=dt).to(
                    self._dev, non_blocking=True
                )
                eps = torch.randn(
                    (self._batch_size, self._chunk_len, vae_grid, vae_grid, vae_ch),
                    generator=self._noise_gen,
                    dtype=dt,
                ).to(self._dev, non_blocking=True)
                pa_hidden = (
                    draw_spatial_rect_masks(
                        self._batch_size * self._chunk_len,
                        grid=PA_GRID,
                        gen=self._noise_gen,
                    )
                    .reshape(self._batch_size, self._chunk_len, PA_GRID * PA_GRID)
                    .to(self._dev, non_blocking=True)
                )
            mask = torch.ones(
                (self._batch_size, self._chunk_len), dtype=torch.bool, device=self._dev
            )
            sample: dict[str, Tensor] = {
                "obs": obs_u8,
                "u": u,
                "eps": eps,
                "pa_hidden": pa_hidden,
                "a": raw.action.to(device=self._dev, dtype=dt, non_blocking=True),
                "reset": raw.reset.to(
                    device=self._dev, dtype=torch.bool, non_blocking=True
                ),
                "seg_id": raw.seg_id.to(
                    device=self._dev, dtype=torch.long, non_blocking=True
                ),
                "query_valid": raw.query_valid.to(
                    device=self._dev, dtype=torch.bool, non_blocking=True
                ),
                "src_offset": raw.src_offset.to(
                    device=self._dev, dtype=torch.long, non_blocking=True
                ),
                "tgt_offset": raw.tgt_offset.to(
                    device=self._dev, dtype=torch.long, non_blocking=True
                ),
                "delta_t": raw.delta_t.to(
                    device=self._dev, dtype=torch.long, non_blocking=True
                ),
                "target_action": raw.target_action.to(
                    device=self._dev, dtype=dt, non_blocking=True
                ),
                "mask": mask,
            }
            if self._chunk_len >= 8:
                self._last_obs = obs_u8[0, -8:].detach()
            else:
                flat_obs = obs_u8.reshape(-1, 3, out_sz, out_sz)
                self._last_obs = flat_obs[-min(8, len(flat_obs)) :].detach()
            if self._learner == "pc-alm":
                sample = {k: v[0] for k, v in sample.items()}
        else:
            assert self.stream is not None
            chunk = self.stream.next_chunk(self._chunk_len)
            u = torch.rand(chunk.obs.shape, generator=self._noise_gen, dtype=dt)
            eps = torch.randn(
                (self._chunk_len, vae_grid, vae_grid, vae_ch),
                generator=self._noise_gen,
                dtype=dt,
            )
            pa_hidden = draw_spatial_rect_masks(
                self._chunk_len, grid=PA_GRID, gen=self._noise_gen
            )
            sample = chunk_to_sample(
                chunk,
                u=u,
                eps=eps,
                pa_hidden=pa_hidden,
                dtype=dt,
                device=self._dev,
            )
            self._last_obs = chunk.obs[-min(8, len(chunk.obs)) :].clone()

        if self._learner == "pc-alm":
            assert self._net is not None and self._run is not None
            self._run.write({self._net.prev: sample})
            for _ in range(STEPS_PER_BATCH):
                self._run.step(self._net.tau.period)
            vs = self._run.read(self._net.vae_stats)
            ps_loss = (
                float(self._run.read(self._net.pa_stats)["loss"])
                if self._net.pa_stats is not None
                else 0.0
            )
            ws = self._run.read(self._net.wm_stats)
            n_val = float(ws["n_valid"])
            self._acc += torch.tensor(
                [
                    float(vs["elbo"]),
                    float(vs["nll"]),
                    float(vs["kl"]),
                    float(vs["sq"]),
                    ps_loss,
                    float(ws["loss"]) * n_val,
                    n_val,
                    1.0,
                ],
                dtype=torch.float64,
                device=self._dev,
            )
        else:
            assert self._bp_state is not None
            out = bp_chunk_step(
                vae=self.models.vae,
                pa_encoder=self.models.pa_encoder,
                pa_predictor=self.models.pa_predictor,
                world_model=self.models.world_model,
                action_predictor=self.models.action_predictor,
                state=self._bp_state,
                optimizers=self._bp_opts,
                sample=sample,
                dt_step=self._dt_step,
                beta=self._beta,
                precision=self._precision,
                glimpse_micro_batch=self._glimpse_micro_batch,
            )
            n_val_t = out["n_valid"].detach().to(device=self._dev, dtype=torch.float64)
            self._acc[0] += (
                out["elbo"].detach().to(device=self._dev, dtype=torch.float64)
            )
            self._acc[1] += (
                out["nll"].detach().to(device=self._dev, dtype=torch.float64)
            )
            self._acc[2] += out["kl"].detach().to(device=self._dev, dtype=torch.float64)
            self._acc[3] += out["sq"].detach().to(device=self._dev, dtype=torch.float64)
            self._acc[4] += (
                out["pa_loss"].detach().to(device=self._dev, dtype=torch.float64)
            )
            self._acc[5] += (
                out["wm_loss"].detach().to(device=self._dev, dtype=torch.float64)
                * n_val_t
            )
            self._acc[6] += n_val_t
            self._acc[7] += 1.0

    def log(self) -> dict[str, float | None]:
        elbo, nll, kl, sq, pa_loss, wm_sum, n_val, chunks = self._acc.tolist()
        self._acc.zero_()
        if not chunks:
            return dict.fromkeys(
                ["elbo", "nll", "kl", "sq", "pa_loss", "wm_loss", "log_sigma"]
            )
        return {
            "elbo": elbo / chunks,
            "nll": nll / chunks,
            "kl": kl / chunks,
            "sq": sq / chunks,
            "pa_loss": pa_loss / chunks if self.models.pa_encoder is not None else None,
            "wm_loss": wm_sum / n_val if n_val > 0 else None,
            "log_sigma": float(self.models.vae.log_sigma.detach()),
        }

    def rows(self) -> dict[str, list[dict[str, Any]]]:
        return {}

    def evaluate(self, split: str) -> dict[str, float]:
        del split
        return self._eval_set.evaluate(
            self.models,
            policy=self.conf.data.policy,
            precision=self.conf.model.precision,
        )

    def diverged(self, row: Mapping[str, float]) -> str | None:
        bad = [k for k, x in row.items() if not math.isfinite(x)]
        return f"{', '.join(bad)} not finite" if bad else None

    def objective(
        self, row: Mapping[str, Any] | None, *, diverged: bool
    ) -> float | None:
        if diverged or row is None:
            return None
        return row.get("objective")

    def modules(self) -> dict[str, nn.Module]:
        return self.models.modules()

    def visualize(self, out: Path) -> None:
        if self._last_obs is None:
            return
        out.mkdir(parents=True, exist_ok=True)
        write_png(
            out / "recon.png",
            vae_picture(self.models.vae, self._last_obs.detach().cpu()),
        )

    def resume_state(self) -> tuple[Mapping[str, Any], dict[str, Any]]:
        host: dict[str, Any] = {
            "noise_gen": self._noise_gen.get_state(),
            "acc": self._acc.detach().cpu().clone(),
            "last_obs": (
                None
                if self._last_obs is None
                else self._last_obs.detach().cpu().clone()
            ),
        }
        if self._batched:
            assert self.batch_stream is not None
            host["batch_stream"] = self.batch_stream.state_dict()
        else:
            assert self.stream is not None
            host["stream"] = self.stream.state_dict()
        if self._learner == "pc-alm":
            assert self._run is not None
            return self._run.state_dict(), host

        assert self._bp_state is not None
        host["modules"] = {
            name: {k: v.detach().cpu() for k, v in mod.state_dict().items()}
            for name, mod in self.models.modules().items()
        }
        host["bp_opts"] = {
            name: opt.state_dict() for name, opt in self._bp_opts.items()
        }
        host["bp_state"] = self._bp_state.state_dict()
        return {}, host

    def final(self) -> dict[str, dict[str, Any]]:
        if not self.conf.measure.posthoc_final:
            return {}
        ref_vae = None
        if self.conf.measure.ref_vae_ckpt:
            tree = torch.load(
                self.conf.measure.ref_vae_ckpt, map_location="cpu", weights_only=True
            )
            ref_models = build_models(self.conf)
            saved = tree["modules"]["vae"] if "modules" in tree else tree
            ref_models.vae.load_state_dict(saved)
            ref_vae = ref_models.vae
        row = evaluate_checkpoint(
            self.conf,
            self.models,
            train_sources=self._train_sources,
            eval_source=self._eval_source,
            out_dir=self._run_dir / "posthoc",
            ref_vae=ref_vae,
            run_posthoc=True,
        )
        return {"posthoc": row}

    def close(self) -> None:
        if self._run is not None:
            self._run.shutdown()
            self._run = None


class SaccadeProgram:
    """``runner.Program`` for ``program='saccade'``."""

    def build(
        self, conf: SaccadeConf, run_dir: Path, resume: Mapping[str, Any] | None
    ) -> SaccadeBuilt:
        return SaccadeBuilt(conf, run_dir, resume)


PROGRAM = SaccadeProgram()
