"""Structured configuration dataclasses for ``exp/saccade`` (no torch import).

Registering ``SaccadeConf`` as ``"run_schema"`` in Hydra's ``ConfigStore`` allows
``exp.saccade.compose`` (and ``exp.lib.fleet.jobs.compose_configs``) to compose
presets and CLI overrides cleanly without polluting free-threaded state.
"""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

__all__ = [
    "BACKBONES",
    "LAG_SAMPLINGS",
    "LEARNERS",
    "OPTIMIZER_KINDS",
    "PA_MASK_MODES",
    "PARAM_MODES",
    "PHASES",
    "POLICIES",
    "PRECISIONS",
    "PRETRAIN_OPTIMIZER_KINDS",
    "PROGRAMS",
    "SOURCES",
    "STAGES",
    "CtlConf",
    "DataConf",
    "Div2kDataConf",
    "LsdirDataConf",
    "MeasureConf",
    "ModelConf",
    "OptimConf",
    "SaccadeConf",
    "TimeConf",
    "ToursConf",
    "register_schema",
]

PROGRAMS = ("saccade", "pretrain_vae_pa")
PHASES = ("explore", "confirm")
SOURCES = ("tours", "div2k", "lsdir", "synthetic")
LAG_SAMPLINGS = ("log_uniform", "uniform")
POLICIES = (
    "uniform",
    "r2",
    "random_walk",
    "roomba",
    "correlated_walk",
    "fixation_saccade",
    "levy",
    "ior",
)
LEARNERS = ("bp", "pc-alm")
BACKBONES = ("mingru", "spatial_slot", "window_vit")
PARAM_MODES = ("mup", "sp")
PRECISIONS = ("fp32", "tf32", "bf16")
OPTIMIZER_KINDS = ("rmsprop", "adamw")
PRETRAIN_OPTIMIZER_KINDS = ("adamw", "step_adamw_cosine", "rmsprop")
PA_MASK_MODES = ("single", "multi_block")
STAGES = ("auto", "s1", "s2")
_DEVICE = re.compile(r"cpu|cuda(:\d+)?")


def _check_choice(name: str, value: str, allowed: Sequence[str]) -> None:
    if value not in allowed:
        choices = ", ".join(repr(a) for a in allowed)
        raise ValueError(f"{name} must be one of {choices}, not {value!r}")


def _check_pos_finite(name: str, value: float) -> None:
    if not (0.0 < value < math.inf):
        raise ValueError(f"{name} must be finite and > 0, not {value!r}")


def _check_nonneg_finite(name: str, value: float) -> None:
    if not (0.0 <= value < math.inf):
        raise ValueError(f"{name} must be finite and >= 0, not {value!r}")


@dataclass(kw_only=True)
class TimeConf:
    """Virtual stream step duration and 5-node PC-ALM time constants."""

    frame: float = 0.1  # 10 fps -> 0.1 s per step
    h: float = 4e-3
    lam: float = 2e-3
    r: float = 4e-3
    # 6 * period = 0.012 s for HOPS=4, STEPS_PER_BATCH=6 at period=2 ms
    learn_interval: float = 0.012

    def __post_init__(self) -> None:
        _check_pos_finite("time.frame", self.frame)
        _check_pos_finite("time.h", self.h)
        _check_pos_finite("time.lam", self.lam)
        _check_pos_finite("time.r", self.r)
        _check_pos_finite("time.learn_interval", self.learn_interval)

    @property
    def period(self) -> float:
        """Jacobi simulation step ``h / (1 + h / r)``."""
        return self.h / (1.0 + self.h / self.r)


@dataclass(kw_only=True)
class ToursConf:
    """Prepared 480p Walking Tours dataset coordinates (read by provenance)."""

    data_version: str = "saccade-480p"
    held_out: str = "Zurich"


@dataclass(kw_only=True)
class Div2kDataConf:
    """Prepared 720p DIV2K dataset coordinates (read by provenance)."""

    data_version: str = "div2k-720p-10e7fd7e4048"
    train_split: str = "train"
    valid_split: str = "valid"
    held_out: str = "valid"


@dataclass(kw_only=True)
class LsdirDataConf:
    """Prepared 720p LSDIR dataset coordinates (read by provenance)."""

    data_version: str = "lsdir-720p"
    train_split: str = "train"
    valid_split: str = "valid"
    held_out: str = "valid"


@dataclass(kw_only=True)
class DataConf:
    """Causal monocular stream & foveated sensor configuration."""

    source: str = "tours"
    tours: ToursConf = field(default_factory=ToursConf)
    div2k: Div2kDataConf = field(default_factory=Div2kDataConf)
    lsdir: LsdirDataConf = field(default_factory=LsdirDataConf)
    policy: str = "uniform"
    static_steps: int = 1  # 32 in S1, 1 in S2/S3
    chunk_size: int = 16  # 16 main, 10 for c=10, 1 for B=1 / MinGRUTrace
    batch_size: int = 1
    glimpse_micro_batch: int = 256
    lag_sampling: str = "log_uniform"
    shuffle: bool = False
    gpu_fovea: bool = False
    s_max: int = 64
    src_width: int = 854
    src_height: int = 480
    out_size: int = 128
    retention_radius: float = 28.0
    cutoff_radius: float = 480.0
    # Dedicated VAE+PA pretraining gaze/foveation/mask settings
    pretrain_k_gaze: int = 8
    pretrain_variable_fovea: bool = False
    pretrain_r_min: float = 8.0
    pretrain_r_max: float = 64.0
    pretrain_big_r_min: float = 160.0
    pretrain_big_r_max: float = 1440.0
    pa_mask_mode: str = "single"
    # Used only when source == "synthetic"
    synthetic_videos: int = 2
    synthetic_frames: int = 64
    synthetic_eval_frames: int = 128

    def __post_init__(self) -> None:
        _check_choice("data.source", self.source, SOURCES)
        _check_choice("data.policy", self.policy, POLICIES)
        _check_choice("data.lag_sampling", self.lag_sampling, LAG_SAMPLINGS)
        _check_choice("data.pa_mask_mode", self.pa_mask_mode, PA_MASK_MODES)
        for name in (
            "static_steps",
            "chunk_size",
            "batch_size",
            "glimpse_micro_batch",
            "s_max",
            "pretrain_k_gaze",
            "synthetic_videos",
            "synthetic_frames",
            "synthetic_eval_frames",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"data.{name} must be >= 1, got {getattr(self, name)}")
        if self.src_width < 2 or self.src_height < 2:
            raise ValueError("data.src_width and src_height must be >= 2")
        if self.out_size < 8 or self.out_size % 8 != 0:
            raise ValueError(
                f"data.out_size must be a positive multiple of 8, got {self.out_size}"
            )
        if not (0.0 <= self.retention_radius < self.cutoff_radius < math.inf):
            raise ValueError(
                "data.retention_radius and cutoff_radius must satisfy "
                f"0 <= r < R < inf, got r={self.retention_radius}, R={self.cutoff_radius}"
            )
        _check_nonneg_finite("data.pretrain_r_min", self.pretrain_r_min)
        _check_nonneg_finite("data.pretrain_r_max", self.pretrain_r_max)
        _check_pos_finite("data.pretrain_big_r_min", self.pretrain_big_r_min)
        _check_pos_finite("data.pretrain_big_r_max", self.pretrain_big_r_max)
        if self.pretrain_r_min > self.pretrain_r_max:
            raise ValueError(
                "data.pretrain_r_min must be <= pretrain_r_max, "
                f"got {self.pretrain_r_min} > {self.pretrain_r_max}"
            )
        if self.pretrain_big_r_min > self.pretrain_big_r_max:
            raise ValueError(
                "data.pretrain_big_r_min must be <= pretrain_big_r_max, "
                f"got {self.pretrain_big_r_min} > {self.pretrain_big_r_max}"
            )
        if self.pretrain_variable_fovea:
            out_half_diag = math.hypot(
                (self.out_size - 1) * 0.5, (self.out_size - 1) * 0.5
            )
            if not (self.pretrain_r_max < out_half_diag < self.pretrain_big_r_min):
                raise ValueError(
                    "data.pretrain_variable_fovea requires "
                    f"pretrain_r_max ({self.pretrain_r_max}) < out_half_diag "
                    f"({out_half_diag:.6f}) < pretrain_big_r_min ({self.pretrain_big_r_min})"
                )


@dataclass(kw_only=True)
class ModelConf:
    """3-stage model architecture, learner type, and precision settings."""

    learner: str = "bp"
    backbone: str = "mingru"
    use_trace: bool = False
    use_pa: bool = True
    param: str = "mup"
    precision: str = "bf16"
    compile_model: bool = True
    init_vae_pa_from: str | None = None
    freeze_vae_pa: bool = False

    # Stage 1 VAE (p8c8)
    vae_patch: int = 8
    vae_channels: int = 8
    vae_width: int = 64
    beta: float = 1.0

    # Stage 2 PA
    pa_width: int = 384
    pa_heads: int = 6
    pa_depth: int = 6
    pa_pred_width: int = 256
    pa_pred_heads: int = 4
    pa_pred_depth: int = 1
    pa_mask_token: bool = True
    pa_checkpoint: bool = False

    # Stage 3 WorldModel + ActionPredictor
    d_belief: int = 512
    wm_layers: int = 4
    wm_entry_channels: int = 128
    wm_mem_grid: int = 4
    wm_d_slot: int = 64
    wm_slot_sigma: float = 0.4
    wm_entry_hidden: int = 512
    wm_entry_mlp: bool = False
    wm_pre_norm: bool = False
    wm_vit_width: int = 384
    wm_vit_heads: int = 6
    wm_vit_depth: int = 2
    wm_window: int = 16
    act_pred_width: int = 256
    act_pred_heads: int = 4
    act_pred_depth: int = 1

    def __post_init__(self) -> None:
        _check_choice("model.learner", self.learner, LEARNERS)
        _check_choice("model.backbone", self.backbone, BACKBONES)
        _check_choice("model.param", self.param, PARAM_MODES)
        _check_choice("model.precision", self.precision, PRECISIONS)
        if not (0.0 <= self.beta < math.inf):
            raise ValueError(f"model.beta must be finite and >= 0, got {self.beta!r}")
        _check_pos_finite("model.wm_slot_sigma", self.wm_slot_sigma)
        for name in (
            "vae_patch",
            "vae_channels",
            "vae_width",
            "pa_width",
            "pa_heads",
            "pa_depth",
            "pa_pred_width",
            "pa_pred_heads",
            "pa_pred_depth",
            "d_belief",
            "wm_layers",
            "wm_entry_channels",
            "wm_mem_grid",
            "wm_d_slot",
            "wm_entry_hidden",
            "wm_vit_width",
            "wm_vit_heads",
            "wm_vit_depth",
            "wm_window",
            "act_pred_width",
            "act_pred_heads",
            "act_pred_depth",
        ):
            if getattr(self, name) < 1:
                raise ValueError(
                    f"model.{name} must be >= 1, got {getattr(self, name)}"
                )
        for w_name, h_name in (
            ("pa_width", "pa_heads"),
            ("pa_pred_width", "pa_pred_heads"),
            ("wm_vit_width", "wm_vit_heads"),
            ("act_pred_width", "act_pred_heads"),
        ):
            w, h = getattr(self, w_name), getattr(self, h_name)
            if w % h != 0:
                raise ValueError(f"model.{w_name} ({w}) must divide {h_name} ({h})")
        if self.backbone == "spatial_slot":
            expected_belief = (self.wm_mem_grid**2) * self.wm_d_slot
            if self.d_belief != expected_belief:
                raise ValueError(
                    f"model.d_belief ({self.d_belief}) must equal "
                    f"wm_mem_grid**2 * wm_d_slot ({expected_belief}) "
                    "when model.backbone == 'spatial_slot'"
                )


@dataclass(kw_only=True)
class OptimConf:
    """Time-constant optimizer configuration (``mujou.pc.optim``)."""

    kind: str = "rmsprop"
    tau: float = 1e5
    vae_tau: float | None = None
    pa_tau: float | None = None
    wm_tau: float | None = None
    tau_m: float = 80.0
    tau_v: float = 300.0
    eps: float = 1e-8
    weight_decay: float = 0.0
    vae_warmup_s: float = 0.0
    pa_warmup_s: float = 0.0
    pretrain_optim: str = "adamw"
    pretrain_lr: float | None = None
    pretrain_decay_steps: int = 0
    pretrain_min_lr: float = 0.0
    pretrain_clip: float = 0.0

    def __post_init__(self) -> None:
        _check_choice("optim.kind", self.kind, OPTIMIZER_KINDS)
        _check_choice(
            "optim.pretrain_optim", self.pretrain_optim, PRETRAIN_OPTIMIZER_KINDS
        )
        _check_pos_finite("optim.tau", self.tau)
        for name in ("vae_tau", "pa_tau", "wm_tau", "pretrain_lr"):
            val = getattr(self, name)
            if val is not None:
                _check_pos_finite(f"optim.{name}", val)
        _check_pos_finite("optim.tau_m", self.tau_m)
        _check_pos_finite("optim.tau_v", self.tau_v)
        _check_pos_finite("optim.eps", self.eps)
        _check_nonneg_finite("optim.weight_decay", self.weight_decay)
        _check_nonneg_finite("optim.vae_warmup_s", self.vae_warmup_s)
        _check_nonneg_finite("optim.pa_warmup_s", self.pa_warmup_s)
        if self.pretrain_decay_steps < 0:
            raise ValueError(
                f"optim.pretrain_decay_steps must be >= 0, got {self.pretrain_decay_steps}"
            )
        _check_nonneg_finite("optim.pretrain_min_lr", self.pretrain_min_lr)
        _check_nonneg_finite("optim.pretrain_clip", self.pretrain_clip)


@dataclass(kw_only=True)
class MeasureConf:
    """Run duration, checkpoint schedule, online Zurich eval, and posthoc settings."""

    stage: str = "auto"
    duration: float = 48000.0
    every: float = 2400.0
    ckpt_every: float = 0.0
    ckpt_times: list[float] = field(default_factory=list)
    eval_n_frames: int = 64
    eval_n_queries: int = 16
    eval_n_clips: int = 32
    eval_clip_len: int = 64
    eval_depths: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    eval_probe_times: list[int] = field(default_factory=lambda: [15, 31, 47, 63])
    eval_deltas: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16])
    posthoc_final: bool = False
    posthoc_steps: int = 1000
    posthoc_batch: int = 64
    posthoc_train_clips: int = 800
    posthoc_eval_clips: int = 100
    posthoc_lr: float = 3e-4
    posthoc_weight_decay: float = 1e-2
    posthoc_val_frac: float = 0.1
    ref_vae_ckpt: str | None = None
    criteria: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_choice("measure.stage", self.stage, STAGES)
        _check_pos_finite("measure.duration", self.duration)
        if self.every < 0.0 or not math.isfinite(self.every):
            raise ValueError(
                f"measure.every must be finite and >= 0, got {self.every!r}"
            )
        if self.ckpt_every < 0.0 or not math.isfinite(self.ckpt_every):
            raise ValueError(
                f"measure.ckpt_every must be finite and >= 0, got {self.ckpt_every!r}"
            )
        if self.ckpt_every > 0.0:
            count = round(self.duration / self.ckpt_every)
            if abs(count * self.ckpt_every - self.duration) > 1e-9 * self.duration:
                raise ValueError(
                    f"measure.duration {self.duration} is not a multiple of "
                    f"measure.ckpt_every {self.ckpt_every}"
                )
            self.ckpt_times = [i * self.ckpt_every for i in range(count + 1)]
        times = self.ckpt_times
        if times != sorted(set(times)) or (times and times[0] < 0.0):
            raise ValueError(f"measure.ckpt_times must increase from >= 0: {times}")
        if times and times[-1] > self.duration:
            raise ValueError(
                f"measure.ckpt_times {times} exceed measure.duration {self.duration}"
            )
        for name in (
            "eval_n_frames",
            "eval_n_queries",
            "eval_n_clips",
            "eval_clip_len",
            "posthoc_steps",
            "posthoc_batch",
            "posthoc_train_clips",
            "posthoc_eval_clips",
        ):
            if getattr(self, name) < 1:
                raise ValueError(
                    f"measure.{name} must be >= 1, got {getattr(self, name)}"
                )
        if not (0.0 <= self.posthoc_weight_decay < math.inf):
            raise ValueError(
                "measure.posthoc_weight_decay must be finite and >= 0, "
                f"got {self.posthoc_weight_decay!r}"
            )
        _check_pos_finite("measure.posthoc_lr", self.posthoc_lr)
        if not (0.0 <= self.posthoc_val_frac < 1.0) or not math.isfinite(
            self.posthoc_val_frac
        ):
            raise ValueError(
                "measure.posthoc_val_frac must lie in [0, 1), "
                f"got {self.posthoc_val_frac!r}"
            )


@dataclass(kw_only=True)
class CtlConf:
    """Logging, resume, visualization, and test-split controls (excluded from group hash)."""

    log_every: float = 16.0
    resume_every: float = 1600.0
    viz_every: float = 2400.0
    eval_test: bool = False

    def __post_init__(self) -> None:
        for name in ("log_every", "resume_every", "viz_every"):
            val = getattr(self, name)
            if val < 0.0 or not math.isfinite(val):
                raise ValueError(f"ctl.{name} must be finite and >= 0, got {val!r}")


@dataclass(kw_only=True)
class SaccadeConf:
    """Top-level configuration for ``exp.saccade.main`` and fleet job submission."""

    name: str = MISSING
    program: str = "saccade"
    seed: int = 0
    device: str = "cpu"
    phase: str = "explore"
    tags: list[str] = field(default_factory=list)
    time: TimeConf = field(default_factory=TimeConf)
    data: DataConf = field(default_factory=DataConf)
    model: ModelConf = field(default_factory=ModelConf)
    optim: OptimConf = field(default_factory=OptimConf)
    measure: MeasureConf = field(default_factory=MeasureConf)
    ctl: CtlConf = field(default_factory=CtlConf)

    def __post_init__(self) -> None:
        _check_choice("program", self.program, PROGRAMS)
        _check_choice("phase", self.phase, PHASES)
        if not _DEVICE.fullmatch(self.device):
            raise ValueError(f"device must be 'cpu' or 'cuda[:i]', not {self.device!r}")
        if self.data.out_size % self.model.vae_patch != 0:
            raise ValueError(
                f"data.out_size ({self.data.out_size}) must divide model.vae_patch ({self.model.vae_patch})"
            )
        if self.program == "pretrain_vae_pa":
            if self.model.use_trace:
                raise ValueError(
                    "program='pretrain_vae_pa' is incompatible with model.use_trace=True"
                )
            if self.model.learner != "bp":
                raise ValueError(
                    f"program='pretrain_vae_pa' requires model.learner='bp', got {self.model.learner!r}"
                )
            if not self.model.use_pa:
                raise ValueError("program='pretrain_vae_pa' requires model.use_pa=True")
            if self.data.pretrain_variable_fovea:
                out_half_diag = math.hypot(
                    (self.data.out_size - 1) * 0.5, (self.data.out_size - 1) * 0.5
                )
                if not (
                    0.0
                    <= self.data.pretrain_r_min
                    <= self.data.pretrain_r_max
                    < out_half_diag
                    < self.data.pretrain_big_r_min
                    <= self.data.pretrain_big_r_max
                    < math.inf
                ):
                    raise ValueError(
                        "pretrain_variable_fovea requires 0 <= pretrain_r_min <= pretrain_r_max "
                        f"< out_half_diag ({out_half_diag:.6f}) < pretrain_big_r_min <= pretrain_big_r_max < inf"
                    )
            advance_dt = (
                self.data.batch_size * self.data.pretrain_k_gaze * self.time.frame
            )
            for t in [*self.measure.ckpt_times, self.measure.duration]:
                k = t / advance_dt
                if abs(k - round(k)) > 1e-6:
                    raise ValueError(
                        f"{t} s is not a whole number of pretrain steps of {advance_dt} s "
                        f"(batch_size={self.data.batch_size} * pretrain_k_gaze={self.data.pretrain_k_gaze} * frame={self.time.frame})"
                    )
            return
        if self.model.use_trace:
            if self.model.backbone != "mingru":
                raise ValueError("model.use_trace requires model.backbone='mingru'")
            if self.data.chunk_size != 1:
                raise ValueError(
                    f"model.use_trace requires data.chunk_size=1, got {self.data.chunk_size}"
                )
            if self.data.batch_size > 1:
                raise ValueError(
                    f"model.use_trace requires data.batch_size=1, got {self.data.batch_size}"
                )
            if self.model.wm_entry_mlp or self.model.wm_pre_norm:
                raise ValueError(
                    "model.use_trace is incompatible with model.wm_entry_mlp or model.wm_pre_norm"
                )
        if self.model.use_trace and self.model.compile_model:
            raise ValueError(
                "model.use_trace and model.compile_model cannot both be True"
            )
        if self.data.batch_size > 1 or self.data.gpu_fovea:
            if self.data.static_steps <= 1:
                raise ValueError(
                    "data.batch_size > 1 and data.gpu_fovea require static mode "
                    f"(data.static_steps > 1), got {self.data.static_steps}"
                )
            if self.data.static_steps % self.data.chunk_size != 0:
                raise ValueError(
                    f"data.static_steps ({self.data.static_steps}) must be a multiple of "
                    f"data.chunk_size ({self.data.chunk_size}) when batch_size > 1 or gpu_fovea=True"
                )
        if (
            self.data.source == "lsdir"
            and self.measure.eval_clip_len < self.data.static_steps
        ):
            raise ValueError(
                f"measure.eval_clip_len ({self.measure.eval_clip_len}) must be >= "
                f"data.static_steps ({self.data.static_steps}) when data.source == 'lsdir'"
            )
        advance_dt = self.data.batch_size * self.data.chunk_size * self.time.frame
        for t in [*self.measure.ckpt_times, self.measure.duration]:
            k = t / advance_dt
            if abs(k - round(k)) > 1e-6:
                raise ValueError(
                    f"{t} s is not a whole number of chunks of {advance_dt} s "
                    f"(batch_size={self.data.batch_size} * chunk_size={self.data.chunk_size} * frame={self.time.frame})"
                )
        if self.model.learner == "pc-alm":
            if self.data.batch_size > 1:
                raise ValueError(
                    f"model.learner='pc-alm' requires data.batch_size=1, got {self.data.batch_size}"
                )
            min_li = 6 * self.time.period
            if self.time.learn_interval < min_li - 1e-12:
                raise ValueError(
                    f"time.learn_interval ({self.time.learn_interval}) must be >= "
                    f"6 * period ({min_li:g}) for 5-node SaccadePC"
                )


def register_schema() -> None:
    """Register ``SaccadeConf`` in Hydra's ``ConfigStore`` under a unique name."""
    ConfigStore.instance().store(name="saccade_run_schema", node=SaccadeConf)


register_schema()
