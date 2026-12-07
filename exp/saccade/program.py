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
from exp.saccade.optim import make_optimizers
from exp.saccade.pa import PA_GRID, draw_spatial_rect_masks
from exp.saccade.pc_net import (
    STEPS_PER_BATCH,
    BPState,
    SaccadePC,
    bp_chunk_step,
    chunk_to_sample,
)
from exp.saccade.runner import Schedule, every
from exp.saccade.schema import SaccadeConf
from exp.saccade.stream import CausalSaccadeStream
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
    chunk_dt = conf.data.chunk_size * conf.time.frame
    m, ctl = conf.measure, conf.ctl
    ckpt_at = (
        tuple(round(t / chunk_dt) for t in m.ckpt_times) if m.ckpt_every == 0.0 else ()
    )
    return Schedule(
        units=round(m.duration / chunk_dt),
        unit="step",
        seconds=chunk_dt,
        log=every(ctl.log_every, chunk_dt),
        evaluate=every(m.every, chunk_dt),
        ckpt=every(m.ckpt_every, chunk_dt),
        ckpt_at=ckpt_at,
        viz=every(ctl.viz_every, chunk_dt),
        resume=every(ctl.resume_every, chunk_dt),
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
            policy_seed=conf.seed,
            query_seed=conf.seed + 1,
        )
        self.models: SaccadeModels = build_models(conf)
        self._eval_set = ZurichEvalSet.from_conf(conf, ev_source)

        self._noise_gen = torch.Generator().manual_seed(conf.seed + NOISE_SEED)
        # Running sums for log(): [elbo, nll, kl, sq, pa_loss, wm_loss*n_valid, n_valid, chunks]
        self._acc = torch.zeros(8, dtype=torch.float64)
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
                tau_m=conf.optim.tau_m,
                tau_v=conf.optim.tau_v,
                eps=conf.optim.eps,
                weight_decay=conf.optim.weight_decay,
                time_scale=float(self._chunk_len),
                param=conf.model.param,
            )
            for name, mod in self.models.modules().items():
                params = [p for p in mod.parameters() if p.requires_grad]
                self._bp_opts[name] = opts_cfg[name].bind(params)
            self._bp_state = BPState.init(
                self.models.world_model,
                s_max=conf.data.s_max,
                use_trace=conf.model.use_trace,
                dtype=self.models.vae.log_sigma.dtype,
                device=conf.device,
            )

        if resume is not None:
            h = resume["host"]
            self.stream.load_state_dict(h["stream"])
            self._noise_gen.set_state(h["noise_gen"])
            self._acc.copy_(h["acc"])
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
        chunk = self.stream.next_chunk(self._chunk_len)
        dt = self.models.vae.log_sigma.dtype
        vae_grid = self.conf.data.out_size // self.conf.model.vae_patch
        vae_ch = self.conf.model.vae_channels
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
            )
            n_val = float(out["n_valid"])
            self._acc += torch.tensor(
                [
                    float(out["elbo"]),
                    float(out["nll"]),
                    float(out["kl"]),
                    float(out["sq"]),
                    float(out["pa_loss"]),
                    float(out["wm_loss"]) * n_val,
                    n_val,
                    1.0,
                ],
                dtype=torch.float64,
            )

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
        write_png(out / "recon.png", vae_picture(self.models.vae, self._last_obs))

    def resume_state(self) -> tuple[Mapping[str, Any], dict[str, Any]]:
        host: dict[str, Any] = {
            "stream": self.stream.state_dict(),
            "noise_gen": self._noise_gen.get_state(),
            "acc": self._acc.clone(),
            "last_obs": None if self._last_obs is None else self._last_obs.clone(),
        }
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
