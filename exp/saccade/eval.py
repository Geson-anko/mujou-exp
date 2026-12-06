"""Evaluation protocol, Layer 1 baselines, 3-axis decomposition, and posthoc
probes/decoders (``fixed_target``, ``GlimpseDecoder``, ``SceneDecoder``) for
``exp/saccade``.

Supports both real 480p Walking Tours (``Zurich`` held-out, training videos
for posthoc fitting) and ``SyntheticVideoSource`` for deterministic CPU tests.
Never imports ``exp.vision`` or ``torch.optim``.
"""

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, override

import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F

from exp.lib import ckpt
from exp.lib.elbo import gauss_kl
from exp.lib.metrics import PROBE_RIDGES, effective_rank
from exp.lib.optim import adam
from exp.lib.png import tile, write_png
from exp.lib.provenance import configure_determinism
from exp.lib.rundir import write_json
from exp.saccade.compose import from_dict
from exp.saccade.data import (
    SyntheticVideoSource,
    VideoFrameSource,
    eval_clip_starts,
    open_video_source,
    tours_data_root,
    train_videos,
)
from exp.saccade.fovea import action_to_focus, focus_resize
from exp.saccade.pa import (
    PA_GRID,
    PAEncoder,
    PAPredictor,
    build_pa,
    draw_spatial_rect_masks,
    encode_full,
    pa_terms,
)
from exp.saccade.policies import make_policy
from exp.saccade.schema import SaccadeConf
from exp.saccade.stream import CUTOFF_RADIUS, OUT_SIZE, RETENTION_RADIUS
from exp.saccade.vae import PatchVAE, build_vae, merge
from exp.saccade.world_model import (
    ActionPredictor,
    CausalWindowViT,
    StatefulMinGRUStack,
    _init_window_vit,
)

__all__ = [
    "EVAL_CTX_SEED",
    "EVAL_SEED",
    "GlimpseDecoder",
    "S1EvalSet",
    "S2EvalSet",
    "SaccadeModels",
    "SceneDecoder",
    "TokenwiseRidge",
    "ZurichEvalSet",
    "apply_tokenwise_ridge",
    "build_models",
    "build_s1_eval_set",
    "build_s2_eval_set",
    "evaluate_checkpoint",
    "fit_glimpse_decoder",
    "fit_scene_decoder",
    "fit_tokenwise_ridge",
    "main",
    "posthoc_run",
]

EVAL_SEED = 4242
EVAL_CTX_SEED = 101
_DECODER_LR = 3e-4
_NEAR_THRESHOLD = 0.3
_FAR_THRESHOLD = 0.5
_MAX_PNG_SHOWN = 8


@dataclass
class SaccadeModels:
    """Container holding all 3 stages of ``exp/saccade`` modules."""

    vae: PatchVAE
    pa_encoder: PAEncoder | None
    pa_predictor: PAPredictor | None
    world_model: StatefulMinGRUStack | CausalWindowViT
    action_predictor: ActionPredictor

    def modules(self) -> dict[str, nn.Module]:
        """Module dictionary keyed consistently with ``make_optimizers`` & checkpoints."""
        mods: dict[str, nn.Module] = {
            "vae": self.vae,
            "wm": self.world_model,
            "act_pred": self.action_predictor,
        }
        if self.pa_encoder is not None and self.pa_predictor is not None:
            mods["pa_enc"] = self.pa_encoder
            mods["pa_pred"] = self.pa_predictor
        return mods


def build_models(
    conf: SaccadeConf,
    *,
    seed: int | None = None,
    device: str | None = None,
) -> SaccadeModels:
    """Deterministically construct 3-stage models from ``SaccadeConf``."""
    s = conf.seed if seed is None else seed
    dev = conf.device if device is None else device
    m = conf.model

    vae = build_vae(
        seed=s,
        device=dev,
        patch=m.vae_patch,
        channels=m.vae_channels,
        width=m.vae_width,
    )
    vae_tok_dim = 4 * m.vae_channels
    if m.use_pa:
        pa_enc, pa_pred = build_pa(
            seed=s + 1,
            device=dev,
            dim_in=vae_tok_dim,
            grid=PA_GRID,
            width=m.pa_width,
            heads=m.pa_heads,
            depth=m.pa_depth,
            pred_width=m.pa_pred_width,
            pred_heads=m.pa_pred_heads,
            pred_depth=m.pa_pred_depth,
            mask_token=m.pa_mask_token,
            checkpoint_blocks=m.pa_checkpoint,
            param=m.param,
        )
        d_in_pa = m.pa_width
    else:
        pa_enc, pa_pred = None, None
        d_in_pa = vae_tok_dim

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s + 2)
        wm: StatefulMinGRUStack | CausalWindowViT
        if m.backbone == "mingru":
            wm = StatefulMinGRUStack(
                d_in_pa=d_in_pa,
                grid=PA_GRID,
                entry_channels=m.wm_entry_channels,
                d_model=m.d_belief,
                layers=m.wm_layers,
            )
        else:
            wm = CausalWindowViT(
                d_in_pa=d_in_pa,
                grid=PA_GRID,
                entry_channels=m.wm_entry_channels,
                width=m.wm_vit_width,
                heads=m.wm_vit_heads,
                depth=m.wm_vit_depth,
                d_out=m.d_belief,
                window=m.wm_window,
            )
            _init_window_vit(wm, param=m.param)
        torch.manual_seed(s + 3)
        act_pred = ActionPredictor(
            d_belief=m.d_belief,
            width=m.act_pred_width,
            heads=m.act_pred_heads,
            target_dim=d_in_pa,
            grid=PA_GRID,
        )

    return SaccadeModels(
        vae=vae,
        pa_encoder=pa_enc,
        pa_predictor=pa_pred,
        world_model=wm.to(dev),
        action_predictor=act_pred.to(dev),
    )


def _warp_glimpses(
    frames_u8: Tensor,
    actions: Tensor,
    *,
    out_size: int = OUT_SIZE[0],
    retention_radius: float = RETENTION_RADIUS,
    cutoff_radius: float = CUTOFF_RADIUS,
) -> Tensor:
    """Warp ``frames_u8`` ``(N, 3, H, W)`` at ``actions`` ``(N, 2)`` into uint8 ``(N, 3, S, S)``."""
    n, _, h, w = frames_u8.shape
    frames_f = frames_u8.float() / 255.0
    focus = action_to_focus(actions.float(), (w, h))
    warped = focus_resize(
        frames_f,
        focus,
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
        out_size=(out_size, out_size),
        decay_rate=None,
    )
    return (warped * 255.0).round().clamp(0, 255).to(torch.uint8)


def _squash_frames(frames: Tensor, *, size: int = OUT_SIZE[0]) -> Tensor:
    """Area-resize full ``(N, 3, H, W)`` frames to float ``[0, 1]`` ``(N, 3, size, size)``."""
    f = frames.float() / 255.0 if frames.dtype == torch.uint8 else frames.float()
    if f.shape[-2:] == (size, size):
        return f
    return F.interpolate(f, size=(size, size), mode="area")


def _scan_trajectory(
    policy_name: str,
    steps: int,
    gen: torch.Generator,
    *,
    reset_each_step: bool = False,
) -> Tensor:
    """Generate ``(steps, 2)`` float32 actions from ``policy_name``."""
    pol = make_policy(policy_name)
    pol.reset(gen)
    coords: list[tuple[float, float]] = []
    for i in range(steps):
        if reset_each_step and i > 0:
            pol.reset(gen)
        coords.append(pol.step(gen))
    return torch.tensor(coords, dtype=torch.float32)


def _encode_stage12(
    models: SaccadeModels,
    obs_u8: Tensor,
    *,
    precision: str,
    batch_size: int = 128,
) -> tuple[Tensor, Tensor]:
    """Return ``(y_tokens, e_tokens)`` on ``obs_u8``'s device."""
    dev = models.vae.log_sigma.device
    ys: list[Tensor] = []
    es: list[Tensor] = []
    for chunk in obs_u8.split(batch_size):
        x = chunk.to(dev)
        mu, _ = models.vae.posterior(x)
        y = merge(mu).detach()
        if models.pa_encoder is not None:
            e = encode_full(models.pa_encoder, y, precision=precision)
        else:
            e = y
        ys.append(y)
        es.append(e)
    return torch.cat(ys, dim=0), torch.cat(es, dim=0)


def _vae_sanity(
    vae: PatchVAE, obs_u8: Tensor, *, batch_size: int = 128
) -> dict[str, float]:
    """Compute ``used`` (mean KL > 0.01 nats), ``vae_mse``, and ``log_sigma``."""
    dev = vae.log_sigma.device
    kl_sum = torch.zeros(vae.channels, dtype=torch.float64, device=dev)
    patch_count = 0
    sq_sum = 0.0
    pix_count = 0
    for chunk in obs_u8.split(batch_size):
        x = chunk.to(dev)
        mu, logvar = vae.posterior(x)
        kl = gauss_kl(mu, logvar)  # (B, G, G, C)
        kl_sum += kl.flatten(0, -2).double().sum(0)
        patch_count += kl.shape[0] * kl.shape[1] * kl.shape[2]
        y_hat = vae.decode(mu).clamp(0.0, 1.0)
        x_f = x.to(y_hat.dtype) / 255.0
        sq_sum += float((y_hat - x_f).square().double().sum())
        pix_count += x.numel()
    kl_mean = kl_sum / max(patch_count, 1)
    used = int((kl_mean > 0.01).sum().item())
    return {
        "used": float(used),
        "vae_mse": sq_sum / max(pix_count, 1),
        "log_sigma": float(vae.log_sigma.detach()),
    }


def _pa_sanity(
    models: SaccadeModels,
    y_tokens: Tensor,
    e_pooled: Tensor,
    masks: Tensor,
    *,
    precision: str,
) -> dict[str, float]:
    """Compute ``pa_val_rel`` and ``pa_rank`` when PA is active."""
    if models.pa_encoder is None or models.pa_predictor is None:
        return {}
    m = masks.to(y_tokens.device)
    terms = pa_terms(
        models.pa_encoder, models.pa_predictor, y_tokens, m, precision=precision
    )
    pa_mse = float(terms["loss"].detach())
    var_y = float(
        (y_tokens - y_tokens.mean(dim=(0, 1), keepdim=True)).square().mean().detach()
    )
    return {
        "pa_val_rel": pa_mse / max(var_y, 1e-12),
        "pa_rank": effective_rank(e_pooled.cpu()) if e_pooled.shape[0] > 1 else 1.0,
    }


def _run_wm_sequences(
    wm: StatefulMinGRUStack | CausalWindowViT,
    e_seq: Tensor,
    a_seq: Tensor,
) -> tuple[Tensor, list[tuple[Tensor, ...]] | None]:
    """Run ``wm`` over ``(B, T, 64, d_in)`` with segment reset at ``t=0``.

    For ``StatefulMinGRUStack``, also returns per-step recurrent states AFTER
    each step ``t`` (so step ``t``'s input state is ``step_states[t - 1]``).
    """
    b, length = e_seq.shape[:2]
    resets = torch.zeros(b, length, dtype=torch.bool, device=e_seq.device)
    resets[:, 0] = True
    if isinstance(wm, StatefulMinGRUStack):
        states = wm.init_state(b, device=e_seq.device, dtype=e_seq.dtype)
        u_seq = wm.encode_inputs(e_seq, a_seq)
        b_list: list[Tensor] = []
        step_states: list[tuple[Tensor, ...]] = []
        for t in range(length):
            bt, states = wm.step_forward(u_seq[:, t], states, reset=resets[:, t])
            b_list.append(bt)
            step_states.append(states)
        return torch.stack(b_list, dim=1), step_states

    seg_ids = torch.zeros(b, length, dtype=torch.long, device=e_seq.device)
    b_seq = wm.forward_windows(e_seq, a_seq, prefix_len=0, segment_ids=seg_ids)
    return b_seq, None


@dataclass(frozen=True)
class S1EvalSet:
    """Common fixed ``Zurich`` query set for Stage 1 static-frame evaluation."""

    frames: Tensor  # (N_frames, 3, H, W) uint8
    target_actions: Tensor  # (N_frames, Q, 2) float32
    target_obs: Tensor  # (N_frames, Q, 3, S, S) uint8
    depths: tuple[int, ...]
    pa_masks: Tensor  # (N_frames * Q, 64) bool
    out_size: int = OUT_SIZE[0]
    retention_radius: float = RETENTION_RADIUS
    cutoff_radius: float = CUTOFF_RADIUS

    @property
    def n_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def n_queries(self) -> int:
        return int(self.target_actions.shape[1])

    @property
    def max_depth(self) -> int:
        return max(self.depths)

    @torch.no_grad()
    def evaluate(
        self,
        models: SaccadeModels,
        *,
        policy: str,
        precision: str = "fp32",
        ctx_seed: int = EVAL_CTX_SEED,
    ) -> dict[str, float]:
        """Evaluate ``models`` scanning ``self.frames`` with ``policy``."""
        dev = models.vae.log_sigma.device
        n_f, q = self.n_frames, self.n_queries
        max_d = self.max_depth

        ctx_gen = torch.Generator().manual_seed(ctx_seed)
        a_ctx = torch.stack(
            [_scan_trajectory(policy, max_d, ctx_gen) for _ in range(n_f)], dim=0
        )  # (N_f, max_d, 2)
        frames_rep = (
            self.frames[:, None]
            .expand(n_f, max_d, *self.frames.shape[1:])
            .reshape(n_f * max_d, *self.frames.shape[1:])
        )
        o_ctx = _warp_glimpses(
            frames_rep,
            a_ctx.reshape(n_f * max_d, 2),
            out_size=self.out_size,
            retention_radius=self.retention_radius,
            cutoff_radius=self.cutoff_radius,
        ).reshape(n_f, max_d, 3, self.out_size, self.out_size)

        _, e_ctx_flat = _encode_stage12(
            models, o_ctx.flatten(0, 1), precision=precision
        )
        e_ctx = e_ctx_flat.reshape(n_f, max_d, 64, -1)

        y_tgt_flat, e_tgt_flat = _encode_stage12(
            models, self.target_obs.flatten(0, 1), precision=precision
        )
        e_tgt = e_tgt_flat.reshape(n_f, q, 64, -1)

        b_seq, _ = _run_wm_sequences(models.world_model, e_ctx, a_ctx.to(dev))

        metrics: dict[str, float] = {}
        metrics.update(_vae_sanity(models.vae, self.target_obs.flatten(0, 1)))
        metrics.update(
            _pa_sanity(
                models,
                y_tgt_flat,
                e_ctx.flatten(0, 1).mean(dim=1),
                self.pa_masks,
                precision=precision,
            )
        )
        wm_feats = b_seq[:, -1] if n_f > 1 else b_seq.flatten(0, 1)
        metrics["wm_rank"] = (
            effective_rank(wm_feats.cpu()) if wm_feats.shape[0] > 1 else 1.0
        )

        var_e = float(
            (e_tgt - e_tgt.mean(dim=(0, 1), keepdim=True))
            .square()
            .mean()
            .clamp(min=1e-12)
        )
        a_q_flat = self.target_actions.to(dev).reshape(n_f * q, 2)
        dt_zero = torch.zeros(n_f * q, dtype=torch.long, device=dev)

        for d in self.depths:
            b_d = (
                b_seq[:, d - 1][:, None, :]
                .expand(n_f, q, b_seq.shape[-1])
                .reshape(n_f * q, -1)
            )
            pred = models.action_predictor(b_d, a_q_flat, dt_zero).reshape(
                n_f, q, 64, -1
            )
            mse_d = float((pred - e_tgt).square().mean())
            metrics[f"val_rel_t{d}"] = mse_d / var_e

        # Layer 1 metrics and baselines at final depth max_d.
        b_last = (
            b_seq[:, max_d - 1][:, None, :]
            .expand(n_f, q, b_seq.shape[-1])
            .reshape(n_f * q, -1)
        )
        pred_no_act = models.action_predictor(
            b_last, torch.zeros_like(a_q_flat), dt_zero
        ).reshape(n_f, q, 64, -1)
        copy_pred = e_ctx[:, max_d - 1][:, None].expand_as(e_tgt)

        metrics["val_rel"] = metrics[f"val_rel_t{max_d}"]
        metrics["wm_val_rel"] = metrics["val_rel"]
        metrics["val_rel_no_action"] = (
            float((pred_no_act - e_tgt).square().mean()) / var_e
        )
        metrics["val_rel_copy"] = float((copy_pred - e_tgt).square().mean()) / var_e
        metrics["objective"] = metrics["val_rel"]
        return metrics


def build_s1_eval_set(
    source: VideoFrameSource,
    *,
    n_frames: int = 64,
    n_queries: int = 16,
    depths: Sequence[int] = (1, 2, 4, 8, 16, 32),
    out_size: int = OUT_SIZE[0],
    retention_radius: float = RETENTION_RADIUS,
    cutoff_radius: float = CUTOFF_RADIUS,
    seed: int = EVAL_SEED,
) -> S1EvalSet:
    """Build deterministic S1 common fixed query set from ``source``."""
    starts = eval_clip_starts(len(source), clips=n_frames, length=1, seed=seed)
    frames = source.read_slice(starts.tolist())
    gen = torch.Generator().manual_seed(seed + 1)
    a_q = (
        torch.rand((n_frames, n_queries, 2), generator=gen, dtype=torch.float32) * 2.0
        - 1.0
    )
    frames_rep = (
        frames[:, None]
        .expand(n_frames, n_queries, *frames.shape[1:])
        .reshape(n_frames * n_queries, *frames.shape[1:])
    )
    o_q = _warp_glimpses(
        frames_rep,
        a_q.reshape(n_frames * n_queries, 2),
        out_size=out_size,
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
    ).reshape(n_frames, n_queries, 3, out_size, out_size)
    mask_gen = torch.Generator().manual_seed(seed + 4)
    pa_masks = draw_spatial_rect_masks(n_frames * n_queries, grid=PA_GRID, gen=mask_gen)
    return S1EvalSet(
        frames=frames,
        target_actions=a_q,
        target_obs=o_q,
        depths=tuple(sorted(int(d) for d in depths)),
        pa_masks=pa_masks,
        out_size=out_size,
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
    )


@dataclass(frozen=True)
class S2EvalSet:
    """Common fixed ``Zurich`` query set for Stage 2/3 continuous stream evaluation."""

    clips: Tensor  # (N_clips, clip_len, 3, H, W) uint8
    probe_times: tuple[int, ...]
    deltas: tuple[int, ...]
    spatial_actions: Tensor  # (N_clips, n_probes, Q_spatial, 2)
    spatial_obs: Tensor  # (N_clips, n_probes, Q_spatial, 3, S, S) uint8
    probe_actions: Tensor  # (N_clips, n_probes, 2)
    probe_obs_t: Tensor  # (N_clips, n_probes, 3, S, S) uint8
    fixed_future_obs: Tensor  # (N_clips, n_probes, n_deltas, 3, S, S) uint8
    simul_actions: Tensor  # (N_clips, n_probes, n_deltas, Q_simul, 2)
    simul_obs: Tensor  # (N_clips, n_probes, n_deltas, Q_simul, 3, S, S) uint8
    pa_masks: Tensor  # (N_clips * clip_len, 64) bool
    out_size: int = OUT_SIZE[0]
    retention_radius: float = RETENTION_RADIUS
    cutoff_radius: float = CUTOFF_RADIUS

    @property
    def n_clips(self) -> int:
        return int(self.clips.shape[0])

    @property
    def clip_len(self) -> int:
        return int(self.clips.shape[1])

    def _branched_probe_belief(
        self,
        models: SaccadeModels,
        e_ctx: Tensor,
        a_ctx: Tensor,
        step_states: list[tuple[Tensor, ...]] | None,
        e_probe_t: Tensor,
        a_probe_t: Tensor,
        t: int,
    ) -> Tensor:
        """Compute ``b_t`` after branching at step ``t`` with shared ``(a_probe_t, e_probe_t)``."""
        wm = models.world_model
        if isinstance(wm, StatefulMinGRUStack):
            assert step_states is not None
            n = e_ctx.shape[0]
            prev_states = (
                wm.init_state(n, device=e_ctx.device, dtype=e_ctx.dtype)
                if t == 0
                else step_states[t - 1]
            )
            reset = torch.full((n,), t == 0, dtype=torch.bool, device=e_ctx.device)
            u_t = wm.encode_inputs(e_probe_t, a_probe_t)
            b_t, _ = wm.step_forward(u_t, prev_states, reset=reset)
            return b_t

        # CausalWindowViT: replace step t in causal window [max(0, t-W+1)..t]
        start = max(0, t - wm.window + 1)
        e_win = torch.cat([e_ctx[:, start:t], e_probe_t[:, None]], dim=1)
        a_win = torch.cat([a_ctx[:, start:t], a_probe_t[:, None]], dim=1)
        seg = torch.zeros(
            e_win.shape[0], e_win.shape[1], dtype=torch.long, device=e_win.device
        )
        out = wm.forward_windows(
            e_win, a_win, prefix_len=e_win.shape[1] - 1, segment_ids=seg
        )
        return out[:, 0]

    @torch.no_grad()
    def evaluate(
        self,
        models: SaccadeModels,
        *,
        policy: str,
        precision: str = "fp32",
        ctx_seed: int = EVAL_CTX_SEED,
    ) -> dict[str, float]:
        """Evaluate ``models`` on ``self.clips`` with 3-axis decomposition."""
        dev = models.vae.log_sigma.device
        n_c, length = self.n_clips, self.clip_len
        ctx_gen = torch.Generator().manual_seed(ctx_seed)
        a_ctx = torch.stack(
            [_scan_trajectory(policy, length, ctx_gen) for _ in range(n_c)], dim=0
        )  # (N_c, L, 2)
        o_ctx = _warp_glimpses(
            self.clips.reshape(n_c * length, *self.clips.shape[2:]),
            a_ctx.reshape(n_c * length, 2),
            out_size=self.out_size,
            retention_radius=self.retention_radius,
            cutoff_radius=self.cutoff_radius,
        ).reshape(n_c, length, 3, self.out_size, self.out_size)

        y_ctx_flat, e_ctx_flat = _encode_stage12(
            models, o_ctx.flatten(0, 1), precision=precision
        )
        e_ctx = e_ctx_flat.reshape(n_c, length, 64, -1)
        a_ctx_dev = a_ctx.to(dev)
        b_seq, step_states = _run_wm_sequences(models.world_model, e_ctx, a_ctx_dev)

        metrics: dict[str, float] = {}
        metrics.update(_vae_sanity(models.vae, o_ctx.flatten(0, 1)))
        metrics.update(
            _pa_sanity(
                models,
                y_ctx_flat,
                e_ctx.flatten(0, 1).mean(dim=1),
                self.pa_masks,
                precision=precision,
            )
        )
        wm_feats = b_seq.flatten(0, 1)
        metrics["wm_rank"] = (
            effective_rank(wm_feats.cpu()) if wm_feats.shape[0] > 1 else 1.0
        )

        # Accumulators per axis: list of (pred, pred_no_act, copy_pred, tgt, da_norm)
        axes: dict[
            str, tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]]
        ] = {
            "pure_spatial": ([], [], [], []),
            "pure_temporal_own": ([], [], [], []),
            "pure_temporal_fixed": ([], [], [], []),
            "simultaneous": ([], [], [], []),
        }
        near_errs: list[Tensor] = []
        near_tgts: list[Tensor] = []
        far_errs: list[Tensor] = []
        far_tgts: list[Tensor] = []

        # 1. Pure Spatial (Delta t = 0, a_q != a_t)
        q_sp = self.spatial_actions.shape[2]
        _, e_sp_flat = _encode_stage12(
            models, self.spatial_obs.flatten(0, 2), precision=precision
        )
        e_sp = e_sp_flat.reshape(n_c, len(self.probe_times), q_sp, 64, -1)
        for p_idx, t in enumerate(self.probe_times):
            b_t = b_seq[:, t][:, None, :].expand(n_c, q_sp, -1).reshape(n_c * q_sp, -1)
            a_q = self.spatial_actions[:, p_idx].to(dev).reshape(n_c * q_sp, 2)
            dt_z = torch.zeros(n_c * q_sp, dtype=torch.long, device=dev)
            pred = models.action_predictor(b_t, a_q, dt_z).reshape(n_c, q_sp, 64, -1)
            no_act = models.action_predictor(b_t, torch.zeros_like(a_q), dt_z).reshape(
                n_c, q_sp, 64, -1
            )
            copy_p = e_ctx[:, t][:, None].expand_as(pred)
            tgt = e_sp[:, p_idx]

            axes["pure_spatial"][0].append(pred.reshape(-1, 64, tgt.shape[-1]))
            axes["pure_spatial"][1].append(no_act.reshape(-1, 64, tgt.shape[-1]))
            axes["pure_spatial"][2].append(copy_p.reshape(-1, 64, tgt.shape[-1]))
            axes["pure_spatial"][3].append(tgt.reshape(-1, 64, tgt.shape[-1]))

            da = torch.linalg.vector_norm(
                a_q.reshape(n_c, q_sp, 2) - a_ctx_dev[:, t][:, None, :], dim=-1
            ).reshape(-1)
            pred_r = pred.reshape(-1, 64, tgt.shape[-1])
            tgt_r = tgt.reshape(-1, 64, tgt.shape[-1])
            near_m = da <= _NEAR_THRESHOLD
            far_m = da > _FAR_THRESHOLD
            if bool(near_m.any()):
                near_errs.append((pred_r[near_m] - tgt_r[near_m]).square())
                near_tgts.append(tgt_r[near_m])
            if bool(far_m.any()):
                far_errs.append((pred_r[far_m] - tgt_r[far_m]).square())
                far_tgts.append(tgt_r[far_m])

        # 2. Pure Temporal Own (Delta t > 0, a_q = a_t)
        for t in self.probe_times:
            a_own = a_ctx_dev[:, t]  # (N_c, 2)
            for dt_val in self.deltas:
                if t + dt_val >= length:
                    continue
                frames_f = self.clips[:, t + dt_val]
                o_fut = _warp_glimpses(
                    frames_f,
                    a_own.cpu(),
                    out_size=self.out_size,
                    retention_radius=self.retention_radius,
                    cutoff_radius=self.cutoff_radius,
                )
                _, tgt = _encode_stage12(models, o_fut, precision=precision)
                dt_vec = torch.full((n_c,), dt_val, dtype=torch.long, device=dev)
                pred = models.action_predictor(b_seq[:, t], a_own, dt_vec)
                no_act = models.action_predictor(
                    b_seq[:, t], torch.zeros_like(a_own), dt_vec
                )
                copy_p = e_ctx[:, t]
                axes["pure_temporal_own"][0].append(pred)
                axes["pure_temporal_own"][1].append(no_act)
                axes["pure_temporal_own"][2].append(copy_p)
                axes["pure_temporal_own"][3].append(tgt)

        # 3. Pure Temporal Fixed (Delta t > 0, a_q = a_probe after shared probe gaze at t)
        _, e_probe_t_flat = _encode_stage12(
            models, self.probe_obs_t.flatten(0, 1), precision=precision
        )
        e_probe_t_all = e_probe_t_flat.reshape(n_c, len(self.probe_times), 64, -1)
        _, e_fut_fixed_flat = _encode_stage12(
            models, self.fixed_future_obs.flatten(0, 2), precision=precision
        )
        e_fut_fixed = e_fut_fixed_flat.reshape(
            n_c, len(self.probe_times), len(self.deltas), 64, -1
        )
        for p_idx, t in enumerate(self.probe_times):
            a_pr = self.probe_actions[:, p_idx].to(dev)
            e_pr_t = e_probe_t_all[:, p_idx]
            b_probe = self._branched_probe_belief(
                models, e_ctx, a_ctx_dev, step_states, e_pr_t, a_pr, t
            )
            for d_idx, dt_val in enumerate(self.deltas):
                if t + dt_val >= length:
                    continue
                dt_vec = torch.full((n_c,), dt_val, dtype=torch.long, device=dev)
                pred = models.action_predictor(b_probe, a_pr, dt_vec)
                no_act = models.action_predictor(
                    b_probe, torch.zeros_like(a_pr), dt_vec
                )
                tgt = e_fut_fixed[:, p_idx, d_idx]
                axes["pure_temporal_fixed"][0].append(pred)
                axes["pure_temporal_fixed"][1].append(no_act)
                axes["pure_temporal_fixed"][2].append(e_pr_t)
                axes["pure_temporal_fixed"][3].append(tgt)

        # 4. Simultaneous (Delta t > 0, a_q != a_t)
        q_sim = self.simul_actions.shape[3]
        _, e_sim_flat = _encode_stage12(
            models, self.simul_obs.flatten(0, 3), precision=precision
        )
        e_sim = e_sim_flat.reshape(
            n_c, len(self.probe_times), len(self.deltas), q_sim, 64, -1
        )
        for p_idx, t in enumerate(self.probe_times):
            b_t = (
                b_seq[:, t][:, None, :].expand(n_c, q_sim, -1).reshape(n_c * q_sim, -1)
            )
            for d_idx, dt_val in enumerate(self.deltas):
                if t + dt_val >= length:
                    continue
                a_q = (
                    self.simul_actions[:, p_idx, d_idx].to(dev).reshape(n_c * q_sim, 2)
                )
                dt_vec = torch.full(
                    (n_c * q_sim,), dt_val, dtype=torch.long, device=dev
                )
                pred = models.action_predictor(b_t, a_q, dt_vec).reshape(
                    n_c, q_sim, 64, -1
                )
                no_act = models.action_predictor(
                    b_t, torch.zeros_like(a_q), dt_vec
                ).reshape(n_c, q_sim, 64, -1)
                copy_p = e_ctx[:, t][:, None].expand_as(pred)
                tgt = e_sim[:, p_idx, d_idx]

                axes["simultaneous"][0].append(pred.reshape(-1, 64, tgt.shape[-1]))
                axes["simultaneous"][1].append(no_act.reshape(-1, 64, tgt.shape[-1]))
                axes["simultaneous"][2].append(copy_p.reshape(-1, 64, tgt.shape[-1]))
                axes["simultaneous"][3].append(tgt.reshape(-1, 64, tgt.shape[-1]))

                da = torch.linalg.vector_norm(
                    a_q.reshape(n_c, q_sim, 2) - a_ctx_dev[:, t][:, None, :], dim=-1
                ).reshape(-1)
                pred_r = pred.reshape(-1, 64, tgt.shape[-1])
                tgt_r = tgt.reshape(-1, 64, tgt.shape[-1])
                near_m = da <= _NEAR_THRESHOLD
                far_m = da > _FAR_THRESHOLD
                if bool(near_m.any()):
                    near_errs.append((pred_r[near_m] - tgt_r[near_m]).square())
                    near_tgts.append(tgt_r[near_m])
                if bool(far_m.any()):
                    far_errs.append((pred_r[far_m] - tgt_r[far_m]).square())
                    far_tgts.append(tgt_r[far_m])

        all_preds: list[Tensor] = []
        all_no_act: list[Tensor] = []
        all_copy: list[Tensor] = []
        all_tgts: list[Tensor] = []

        for ax_name, (p_l, na_l, cp_l, t_l) in axes.items():
            if not p_l:
                continue
            p_cat = torch.cat(p_l, dim=0)
            na_cat = torch.cat(na_l, dim=0)
            cp_cat = torch.cat(cp_l, dim=0)
            t_cat = torch.cat(t_l, dim=0)
            var_ax = float(
                (t_cat - t_cat.mean(dim=0, keepdim=True))
                .square()
                .mean()
                .clamp(min=1e-12)
            )
            metrics[f"{ax_name}_val_rel"] = (
                float((p_cat - t_cat).square().mean()) / var_ax
            )
            metrics[f"{ax_name}_no_action"] = (
                float((na_cat - t_cat).square().mean()) / var_ax
            )
            metrics[f"{ax_name}_copy"] = (
                float((cp_cat - t_cat).square().mean()) / var_ax
            )
            all_preds.append(p_cat)
            all_no_act.append(na_cat)
            all_copy.append(cp_cat)
            all_tgts.append(t_cat)

        if near_errs:
            n_cat = torch.cat(near_tgts, dim=0)
            var_n = float(
                (n_cat - n_cat.mean(dim=0, keepdim=True))
                .square()
                .mean()
                .clamp(min=1e-12)
            )
            metrics["val_rel_near"] = float(torch.cat(near_errs, dim=0).mean()) / var_n
        if far_errs:
            f_cat = torch.cat(far_tgts, dim=0)
            var_f = float(
                (f_cat - f_cat.mean(dim=0, keepdim=True))
                .square()
                .mean()
                .clamp(min=1e-12)
            )
            metrics["val_rel_far"] = float(torch.cat(far_errs, dim=0).mean()) / var_f

        tot_t = torch.cat(all_tgts, dim=0)
        tot_var = float(
            (tot_t - tot_t.mean(dim=0, keepdim=True)).square().mean().clamp(min=1e-12)
        )
        metrics["val_rel"] = (
            float((torch.cat(all_preds, dim=0) - tot_t).square().mean()) / tot_var
        )
        metrics["wm_val_rel"] = metrics["val_rel"]
        metrics["val_rel_no_action"] = (
            float((torch.cat(all_no_act, dim=0) - tot_t).square().mean()) / tot_var
        )
        metrics["val_rel_copy"] = (
            float((torch.cat(all_copy, dim=0) - tot_t).square().mean()) / tot_var
        )
        metrics["objective"] = metrics["val_rel"]
        return metrics


def build_s2_eval_set(
    source: VideoFrameSource,
    *,
    n_clips: int = 32,
    clip_len: int = 64,
    probe_times: Sequence[int] = (15, 31, 47, 63),
    deltas: Sequence[int] = (1, 2, 4, 8, 16),
    q_spatial: int = 4,
    q_simul: int = 2,
    out_size: int = OUT_SIZE[0],
    retention_radius: float = RETENTION_RADIUS,
    cutoff_radius: float = CUTOFF_RADIUS,
    seed: int = EVAL_SEED,
) -> S2EvalSet:
    """Build deterministic S2 common fixed 3-axis query set from ``source``."""
    starts = eval_clip_starts(len(source), clips=n_clips, length=clip_len, seed=seed)
    all_indices = [f for s in starts.tolist() for f in range(s, s + clip_len)]
    clips = source.read_slice(all_indices).reshape(
        n_clips, clip_len, 3, *source.read_slice([0]).shape[2:]
    )
    valid_probes = tuple(sorted(int(t) for t in probe_times if 0 <= int(t) < clip_len))
    valid_deltas = tuple(sorted(int(d) for d in deltas if int(d) > 0))
    if not valid_probes:
        raise ValueError(f"no probe_times inside [0, {clip_len}): {probe_times}")
    if not valid_deltas:
        raise ValueError(f"deltas must contain >= 1 positive lag, got {deltas}")

    gen = torch.Generator().manual_seed(seed + 2)
    n_p, n_d = len(valid_probes), len(valid_deltas)
    spatial_actions = (
        torch.rand((n_clips, n_p, q_spatial, 2), generator=gen, dtype=torch.float32)
        * 2.0
        - 1.0
    )
    gen_pr = torch.Generator().manual_seed(seed + 3)
    probe_actions = (
        torch.rand((n_clips, n_p, 2), generator=gen_pr, dtype=torch.float32) * 2.0 - 1.0
    )
    simul_actions = (
        torch.rand((n_clips, n_p, n_d, q_simul, 2), generator=gen, dtype=torch.float32)
        * 2.0
        - 1.0
    )

    # Precompute spatial target glimpses.
    sp_frames = torch.stack(
        [clips[:, t] for t in valid_probes], dim=1
    )  # (N_c, n_p, 3, H, W)
    sp_frames_rep = (
        sp_frames[:, :, None]
        .expand(n_clips, n_p, q_spatial, *clips.shape[2:])
        .reshape(n_clips * n_p * q_spatial, *clips.shape[2:])
    )
    spatial_obs = _warp_glimpses(
        sp_frames_rep,
        spatial_actions.reshape(-1, 2),
        out_size=out_size,
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
    ).reshape(n_clips, n_p, q_spatial, 3, out_size, out_size)

    # Precompute shared probe glimpses at t and future probe glimpses at min(t + d, L - 1).
    probe_obs_t = _warp_glimpses(
        sp_frames.reshape(n_clips * n_p, *clips.shape[2:]),
        probe_actions.reshape(-1, 2),
        out_size=out_size,
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
    ).reshape(n_clips, n_p, 3, out_size, out_size)

    fut_frames_list: list[Tensor] = []
    for t in valid_probes:
        row = torch.stack(
            [clips[:, min(t + d, clip_len - 1)] for d in valid_deltas], dim=1
        )
        fut_frames_list.append(row)
    fut_frames = torch.stack(fut_frames_list, dim=1)  # (N_c, n_p, n_d, 3, H, W)

    probe_fut_actions = probe_actions[:, :, None, :].expand(n_clips, n_p, n_d, 2)
    fixed_future_obs = _warp_glimpses(
        fut_frames.reshape(n_clips * n_p * n_d, *clips.shape[2:]),
        probe_fut_actions.reshape(-1, 2),
        out_size=out_size,
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
    ).reshape(n_clips, n_p, n_d, 3, out_size, out_size)

    sim_frames_rep = (
        fut_frames[:, :, :, None]
        .expand(n_clips, n_p, n_d, q_simul, *clips.shape[2:])
        .reshape(n_clips * n_p * n_d * q_simul, *clips.shape[2:])
    )
    simul_obs = _warp_glimpses(
        sim_frames_rep,
        simul_actions.reshape(-1, 2),
        out_size=out_size,
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
    ).reshape(n_clips, n_p, n_d, q_simul, 3, out_size, out_size)

    mask_gen = torch.Generator().manual_seed(seed + 4)
    pa_masks = draw_spatial_rect_masks(n_clips * clip_len, grid=PA_GRID, gen=mask_gen)
    return S2EvalSet(
        clips=clips,
        probe_times=valid_probes,
        deltas=valid_deltas,
        spatial_actions=spatial_actions,
        spatial_obs=spatial_obs,
        probe_actions=probe_actions,
        probe_obs_t=probe_obs_t,
        fixed_future_obs=fixed_future_obs,
        simul_actions=simul_actions,
        simul_obs=simul_obs,
        pa_masks=pa_masks,
        out_size=out_size,
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
    )


class ZurichEvalSet:
    """Unified held-out ``Zurich`` evaluation wrapper supporting S1 and S2."""

    def __init__(
        self,
        *,
        stage: str,
        s1: S1EvalSet | None = None,
        s2: S2EvalSet | None = None,
    ) -> None:
        if stage not in ("s1", "s2"):
            raise ValueError(f"stage must be 's1' or 's2', got {stage!r}")
        self.stage = stage
        self.s1 = s1
        self.s2 = s2

    @classmethod
    def from_conf(
        cls,
        conf: SaccadeConf,
        eval_source: VideoFrameSource,
    ) -> ZurichEvalSet:
        """Build S1 or S2 evaluation set according to ``conf``."""
        stage = conf.measure.stage
        if stage == "auto":
            stage = "s1" if conf.data.static_steps > 1 else "s2"
        if stage == "s1":
            s1 = build_s1_eval_set(
                eval_source,
                n_frames=conf.measure.eval_n_frames,
                n_queries=conf.measure.eval_n_queries,
                depths=conf.measure.eval_depths,
                out_size=conf.data.out_size,
                retention_radius=conf.data.retention_radius,
                cutoff_radius=conf.data.cutoff_radius,
                seed=EVAL_SEED,
            )
            return cls(stage="s1", s1=s1)
        s2 = build_s2_eval_set(
            eval_source,
            n_clips=conf.measure.eval_n_clips,
            clip_len=conf.measure.eval_clip_len,
            probe_times=conf.measure.eval_probe_times,
            deltas=conf.measure.eval_deltas,
            out_size=conf.data.out_size,
            retention_radius=conf.data.retention_radius,
            cutoff_radius=conf.data.cutoff_radius,
            seed=EVAL_SEED,
        )
        return cls(stage="s2", s2=s2)

    def evaluate(
        self,
        models: SaccadeModels,
        *,
        policy: str,
        precision: str = "fp32",
        ctx_seed: int = EVAL_CTX_SEED,
    ) -> dict[str, float]:
        if self.stage == "s1":
            assert self.s1 is not None
            return self.s1.evaluate(
                models, policy=policy, precision=precision, ctx_seed=ctx_seed
            )
        assert self.s2 is not None
        return self.s2.evaluate(
            models, policy=policy, precision=precision, ctx_seed=ctx_seed
        )


# -- Posthoc fixed-target ridge readout ----------------------------------------


@dataclass(frozen=True)
class TokenwiseRidge:
    """Fitted tokenwise linear ridge map ``(N, T, D_in) -> (N, T, D_out)``."""

    mean: Tensor  # (1, T, D_in) float64
    std: Tensor  # (1, T, D_in) float64
    weight: Tensor  # (T, D_in + 1, D_out) float64
    alpha: float

    def predict(self, x: Tensor) -> Tensor:
        """Apply fitted tokenwise linear projection to ``x`` ``(N, T, D_in)``."""
        xd = x.double()
        z = (xd - self.mean.to(xd.device)) / self.std.to(xd.device)
        ones = torch.ones(*z.shape[:-1], 1, dtype=torch.float64, device=z.device)
        aug = torch.cat([z, ones], dim=-1)  # (N, T, D_in + 1)
        return torch.einsum("ntk,tkd->ntd", aug, self.weight.to(z.device)).to(x.dtype)


def _solve_tokenwise_ridge(x_aug: Tensor, y: Tensor, alpha: float) -> Tensor:
    """Solve ``(T, N, D+1) -> (T, N, K)`` in float64."""
    _, n, d1 = x_aug.shape
    xtx = torch.einsum("tni,tnj->tij", x_aug, x_aug)
    xty = torch.einsum("tni,tnk->tik", x_aug, y)
    eye = torch.eye(d1, dtype=torch.float64, device=x_aug.device)
    eye[-1, -1] = 1e-12  # no ridge penalty on intercept, guard singular N=1
    reg = (alpha * max(n, 1)) * eye[None]
    return torch.linalg.solve(xtx + reg, xty)


def fit_tokenwise_ridge(
    pred_train: Tensor,
    target_train: Tensor,
    *,
    alphas: Sequence[float] = PROBE_RIDGES,
) -> TokenwiseRidge:
    """Fit per-token ridge regression mapping ``ActionPredictor`` outputs
    ``(N, 64, D_in)`` to Stage 1 VAE latents ``(N, 64, D_out)``.

    Never fitted on held-out ``Zurich``; selects ``alpha`` on an 80/20 split of
    ``pred_train`` when ``N >= 5`` and refits on all training rows.
    """
    if pred_train.ndim != 3 or target_train.ndim != 3:
        raise ValueError(
            "pred_train and target_train must be 3-D (N, T, D), got "
            f"{tuple(pred_train.shape)} and {tuple(target_train.shape)}"
        )
    if pred_train.shape[:2] != target_train.shape[:2]:
        raise ValueError(
            f"shape mismatch: {tuple(pred_train.shape)} vs {tuple(target_train.shape)}"
        )
    n, _, _ = pred_train.shape
    xd = pred_train.double().cpu()
    yd = target_train.double().cpu()
    mean = xd.mean(0, keepdim=True)
    std = xd.std(0, unbiased=False, keepdim=True).clamp(min=1e-8)

    def make_aug(x: Tensor) -> Tensor:
        z = (x - mean) / std
        ones = torch.ones(*z.shape[:-1], 1, dtype=torch.float64)
        return torch.cat([z, ones], dim=-1).transpose(0, 1)  # (T, N, D+1)

    alpha_list = list(alphas)
    best_alpha = alpha_list[0]
    if n >= 5 and len(alpha_list) > 1:
        cut = max(1, (n * 4) // 5)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
        fit_i, val_i = perm[:cut], perm[cut:]
        x_fit = make_aug(xd[fit_i])
        y_fit = yd[fit_i].transpose(0, 1)
        x_val = make_aug(xd[val_i])
        y_val = yd[val_i].transpose(0, 1)
        best_err = math.inf
        for alpha in alpha_list:
            w = _solve_tokenwise_ridge(x_fit, y_fit, alpha)
            pred_v = torch.einsum("tni,tik->tnk", x_val, w)
            err = float((pred_v - y_val).square().mean())
            if err < best_err:
                best_err = err
                best_alpha = alpha

    x_all = make_aug(xd)
    y_all = yd.transpose(0, 1)
    weight = _solve_tokenwise_ridge(x_all, y_all, best_alpha)
    return TokenwiseRidge(mean=mean, std=std, weight=weight, alpha=best_alpha)


def apply_tokenwise_ridge(ridge: TokenwiseRidge, pred: Tensor) -> Tensor:
    """Evaluate ``ridge`` on ``pred`` ``(N, T, D_in)``."""
    return ridge.predict(pred)


# -- Layer 2b Posthoc Decoders -------------------------------------------------


class _UpStage(nn.Module):
    """Nearest x2 upsample + 3x3 conv + GroupNorm + GELU."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False)
        self.norm = nn.GroupNorm(math.gcd(c_out, 32), c_out)

    @override
    def forward(self, x: Tensor) -> Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return F.gelu(self.norm(self.conv(x)))


class GlimpseDecoder(nn.Module):
    """Lightweight posthoc decoder mapping frozen PA tokens ``(N, 64, d_in)`` -> ``(N, 3, 128, 128)``."""

    def __init__(
        self,
        in_dim: int = 384,
        *,
        grid: int = PA_GRID,
        out_channels: int = 3,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.grid = grid
        self.stages = nn.Sequential(
            _UpStage(in_dim, 192),  # 8 -> 16
            _UpStage(192, 96),  # 16 -> 32
            _UpStage(96, 64),  # 32 -> 64
            _UpStage(64, 32),  # 64 -> 128
        )
        self.out = nn.Conv2d(32, out_channels, 3, 1, 1)

    @override
    def forward(self, tokens: Tensor) -> Tensor:
        n, n_tok, d = tokens.shape
        if n_tok != self.grid * self.grid or d != self.in_dim:
            raise ValueError(
                f"expected ({n}, {self.grid * self.grid}, {self.in_dim}), "
                f"got {tuple(tokens.shape)}"
            )
        feat = tokens.transpose(1, 2).reshape(n, d, self.grid, self.grid)
        return self.out(self.stages(feat))


class SceneDecoder(nn.Module):
    """Lightweight posthoc decoder mapping frozen belief ``b_t`` ``(N, d_belief)`` -> ``(N, 3, 128, 128)``."""

    def __init__(self, d_belief: int = 512, *, out_channels: int = 3) -> None:
        super().__init__()
        self.d_belief = d_belief
        self.embed = nn.Linear(d_belief, 128 * 4 * 4)
        self.unflatten = nn.Unflatten(1, (128, 4, 4))
        self.stages = nn.Sequential(
            _UpStage(128, 128),  # 4 -> 8
            _UpStage(128, 64),  # 8 -> 16
            _UpStage(64, 32),  # 16 -> 32
            _UpStage(32, 32),  # 32 -> 64
            _UpStage(32, 32),  # 64 -> 128
        )
        self.out = nn.Conv2d(32, out_channels, 3, 1, 1)

    @override
    def forward(self, b: Tensor) -> Tensor:
        x = self.unflatten(self.embed(b))
        return self.out(self.stages(x))


def _fit_conv_decoder(
    dec: nn.Module,
    feats_train: Tensor,
    targets_train: Tensor,
    *,
    steps: int,
    batch: int,
    lr: float = _DECODER_LR,
    seed: int = 0,
) -> nn.Module:
    dev = feats_train.device
    dec = dec.to(dev)
    params = list(dec.parameters())
    opt = adam(lr).bind(params)
    gen = torch.Generator().manual_seed(seed)
    n = feats_train.shape[0]
    bs = min(batch, n)
    x_tr = feats_train.detach()
    y_tr = targets_train.detach().to(dev)
    for _ in range(steps):
        idx = torch.randint(n, (bs,), generator=gen).to(dev)
        with torch.enable_grad():
            pred = dec(x_tr[idx])
            loss = (pred - y_tr[idx]).square().mean()
            grads = torch.autograd.grad(loss, params)
        opt.step_(grads, 1.0)
    return dec


def fit_glimpse_decoder(
    e_train: Tensor,
    obs_train_u8: Tensor,
    *,
    steps: int = 1000,
    batch: int = 64,
    lr: float = _DECODER_LR,
    seed: int = 0,
) -> GlimpseDecoder:
    """Fit ``GlimpseDecoder`` on frozen PA tokens ``e_train`` ``(N, 64, D)`` -> ``obs_train_u8``."""
    dec = GlimpseDecoder(in_dim=e_train.shape[-1])
    targets = obs_train_u8.float() / 255.0
    fitted = _fit_conv_decoder(
        dec, e_train.float(), targets, steps=steps, batch=batch, lr=lr, seed=seed
    )
    assert isinstance(fitted, GlimpseDecoder)
    return fitted


def fit_scene_decoder(
    b_train: Tensor,
    frames_train_u8: Tensor,
    *,
    steps: int = 1000,
    batch: int = 64,
    lr: float = _DECODER_LR,
    seed: int = 0,
) -> SceneDecoder:
    """Fit ``SceneDecoder`` on frozen beliefs ``b_train`` ``(N, D)`` -> squash-resized ``frames_train_u8``."""
    mean = b_train.float().mean(0, keepdim=True)
    sd = max(float(b_train.float().var(0, unbiased=False).mean().sqrt()), 1e-12)
    b_std = (b_train.float() - mean) / sd
    targets = _squash_frames(frames_train_u8, size=OUT_SIZE[0])
    dec = SceneDecoder(d_belief=b_train.shape[-1])
    fitted = _fit_conv_decoder(
        dec, b_std, targets, steps=steps, batch=batch, lr=lr, seed=seed
    )
    assert isinstance(fitted, SceneDecoder)
    fitted.register_buffer("_b_mean", mean.cpu(), persistent=False)
    fitted.register_buffer("_b_sd", torch.tensor(sd), persistent=False)
    return fitted


def _eval_scene_decoder(
    dec: SceneDecoder, b_eval: Tensor, frames_eval_u8: Tensor
) -> tuple[float, float, Tensor, Tensor]:
    mean = getattr(dec, "_b_mean", None)
    sd = getattr(dec, "_b_sd", None)
    bf = b_eval.float()
    if isinstance(mean, Tensor) and isinstance(sd, Tensor):
        bf = (bf - mean.to(bf.device)) / sd.to(bf.device)
    with torch.no_grad():
        pred = torch.cat([dec(c).clamp(0.0, 1.0).cpu() for c in bf.split(64)], dim=0)
    tgt = _squash_frames(frames_eval_u8, size=OUT_SIZE[0]).cpu()
    mse = float((pred - tgt).square().mean())
    var_t = float((tgt - tgt.mean(0, keepdim=True)).square().mean().clamp(min=1e-12))
    return mse, mse / var_t, tgt, pred


# -- Posthoc checkpoint & run evaluation ---------------------------------------


def _open_sources_for_eval(
    conf: SaccadeConf,
    *,
    root: Path | None = None,
) -> tuple[list[VideoFrameSource], VideoFrameSource]:
    if conf.data.source == "synthetic":
        d = conf.data
        tr: list[VideoFrameSource] = [
            SyntheticVideoSource(
                d.synthetic_frames,
                height=d.src_height,
                width=d.src_width,
                seed=conf.seed + 100 + i,
            )
            for i in range(d.synthetic_videos)
        ]
        ev = SyntheticVideoSource(
            d.synthetic_eval_frames,
            height=d.src_height,
            width=d.src_width,
            seed=conf.seed + 999,
        )
        return tr, ev
    data_root = tours_data_root(conf.data.tours.data_version) if root is None else root
    held_out = conf.data.tours.held_out
    tr_names = train_videos(data_root, held_out=held_out)
    tr_sources = [open_video_source(data_root, name) for name in tr_names]
    ev_source = open_video_source(data_root, held_out)
    return tr_sources, ev_source


def _probe_steps(clip_len: int) -> list[int]:
    """Select up to 4 evenly spaced probe steps in ``[max(1, clip_len // 4) .. clip_len - 1]``."""
    if clip_len < 4:
        return [clip_len - 1]
    lo = max(1, clip_len // 4)
    hi = clip_len - 1
    if hi - lo + 1 <= 4:
        return list(range(lo, hi + 1))
    return [round(lo + j * (hi - lo) / 3) for j in range(4)]


def _collect_posthoc_samples(
    models: SaccadeModels,
    sources: Sequence[VideoFrameSource],
    *,
    policy: str,
    precision: str,
    n_clips: int,
    clip_len: int,
    static_frame: bool,
    out_size: int,
    retention_radius: float,
    cutoff_radius: float,
    seed: int,
    ref_vae: PatchVAE | None = None,
    max_glimpses: int = 2048,
    clip_batch: int = 16,
) -> dict[str, Tensor]:
    """Roll out ``policy`` on ``n_clips`` clips from ``sources`` and collect
    multi-probe frozen ``(ActionPredictor -> y_q)``, ``(b_t, squash_frame_t)``,
    and capped ``(e_ctx, o_ctx)`` glimpses without retaining full 480p clips."""
    read_len = 1 if static_frame else clip_len
    slots = [len(src) // read_len for src in sources]
    total_slots = sum(slots)
    if total_slots < 1:
        raise ValueError(f"sources too short for read_len={read_len}")
    target_clips = min(n_clips, total_slots)

    # Distribute target_clips evenly across sources with available slots.
    takes = [0] * len(sources)
    rem = target_clips
    while rem > 0:
        progressed = False
        for i, avail in enumerate(slots):
            if takes[i] < avail and rem > 0:
                takes[i] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break

    probe_ts = _probe_steps(clip_len)
    dev = models.vae.log_sigma.device
    ctx_gen = torch.Generator().manual_seed(seed + 50)
    q_gen = torch.Generator().manual_seed(seed + 100)

    e_pred_list: list[Tensor] = []
    y_own_list: list[Tensor] = []
    y_ref_list: list[Tensor] = []
    b_probe_list: list[Tensor] = []
    frame_probe_list: list[Tensor] = []
    e_ctx_list: list[Tensor] = []
    o_ctx_list: list[Tensor] = []
    glimpses_kept = 0

    for i, (src, take) in enumerate(zip(sources, takes, strict=True)):
        if take <= 0:
            continue
        starts = eval_clip_starts(len(src), clips=take, length=read_len, seed=seed + i)
        start_list = starts.tolist()
        for b0 in range(0, len(start_list), clip_batch):
            batch_starts = start_list[b0 : b0 + clip_batch]
            indices = [f for s in batch_starts for f in range(s, s + read_len)]
            raw = src.read_slice(indices)  # (B * read_len, 3, H, W)
            n = len(batch_starts)
            if static_frame:
                clips = raw[:, None].expand(n, clip_len, *raw.shape[1:])
            else:
                clips = raw.reshape(n, clip_len, *raw.shape[1:])

            a_ctx = torch.stack(
                [_scan_trajectory(policy, clip_len, ctx_gen) for _ in range(n)], dim=0
            )
            o_ctx = _warp_glimpses(
                clips.reshape(n * clip_len, *clips.shape[2:]),
                a_ctx.reshape(n * clip_len, 2),
                out_size=out_size,
                retention_radius=retention_radius,
                cutoff_radius=cutoff_radius,
            ).reshape(n, clip_len, 3, out_size, out_size)

            with torch.no_grad():
                _, e_ctx_flat = _encode_stage12(
                    models, o_ctx.flatten(0, 1), precision=precision
                )
                e_ctx = e_ctx_flat.reshape(n, clip_len, 64, -1)
                b_seq, _ = _run_wm_sequences(models.world_model, e_ctx, a_ctx.to(dev))

                for t in probe_ts:
                    src_t = max(0, t - 1)
                    dt_val = 0 if static_frame else (t - src_t)
                    dt_vec = torch.full((n,), dt_val, dtype=torch.long, device=dev)
                    a_q = (
                        torch.rand((n, 2), generator=q_gen, dtype=torch.float32) * 2.0
                        - 1.0
                    )
                    o_q = _warp_glimpses(
                        clips[:, t],
                        a_q,
                        out_size=out_size,
                        retention_radius=retention_radius,
                        cutoff_radius=cutoff_radius,
                    )
                    e_pred_q = models.action_predictor(
                        b_seq[:, src_t], a_q.to(dev), dt_vec
                    )
                    y_own_q = merge(models.vae.posterior(o_q.to(dev))[0]).detach()
                    if ref_vae is not None:
                        ref_dev = ref_vae.log_sigma.device
                        y_ref_q = (
                            merge(ref_vae.posterior(o_q.to(ref_dev))[0])
                            .detach()
                            .to(dev)
                        )
                    else:
                        y_ref_q = y_own_q

                    e_pred_list.append(e_pred_q.detach().cpu())
                    y_own_list.append(y_own_q.detach().cpu())
                    y_ref_list.append(y_ref_q.detach().cpu())
                    b_probe_list.append(b_seq[:, t].detach().cpu())
                    frame_probe_list.append(
                        _squash_frames(clips[:, t], size=out_size).cpu()
                    )

            if glimpses_kept < max_glimpses:
                need = max_glimpses - glimpses_kept
                e_flat = e_ctx.flatten(0, 1)[:need].detach().cpu()
                o_flat = o_ctx.flatten(0, 1)[:need].detach().cpu()
                e_ctx_list.append(e_flat)
                o_ctx_list.append(o_flat)
                glimpses_kept += int(e_flat.shape[0])

    return {
        "e_pred_q": torch.cat(e_pred_list, dim=0),
        "y_own_q": torch.cat(y_own_list, dim=0),
        "y_ref_q": torch.cat(y_ref_list, dim=0),
        "e_ctx": torch.cat(e_ctx_list, dim=0),
        "o_ctx": torch.cat(o_ctx_list, dim=0),
        "b_final": torch.cat(b_probe_list, dim=0),
        "frames_final": torch.cat(frame_probe_list, dim=0),
    }


@torch.no_grad()
def _save_glimpse_png(
    path: Path,
    vae: PatchVAE,
    dec: GlimpseDecoder,
    e_eval: Tensor,
    o_eval_u8: Tensor,
) -> None:
    dev = vae.log_sigma.device
    shown = min(_MAX_PNG_SHOWN, e_eval.shape[0])
    o_s = o_eval_u8[:shown].to(dev)
    e_s = e_eval[:shown].to(dev)
    true_f = (o_s.float() / 255.0).cpu()
    vae_rec = vae.decode(vae.posterior(o_s)[0]).clamp(0.0, 1.0).cpu()
    pa_rec = dec(e_s).clamp(0.0, 1.0).cpu()
    grid = torch.stack([true_f, vae_rec, pa_rec], dim=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, tile(grid))


def _save_scene_png(path: Path, tgt: Tensor, pred: Tensor) -> None:
    shown = min(_MAX_PNG_SHOWN, tgt.shape[0])
    grid = torch.stack([tgt[:shown].cpu(), pred[:shown].cpu()], dim=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, tile(grid))


def evaluate_checkpoint(
    conf: SaccadeConf,
    models: SaccadeModels,
    *,
    train_sources: Sequence[VideoFrameSource],
    eval_source: VideoFrameSource,
    out_dir: Path,
    ref_vae: PatchVAE | None = None,
    posthoc_steps: int | None = None,
    posthoc_batch: int | None = None,
    run_posthoc: bool = True,
) -> dict[str, Any]:
    """Run Layer 1/2a/3-axis eval + optional Layer 2b posthoc probes on one checkpoint."""
    z_eval = ZurichEvalSet.from_conf(conf, eval_source)
    row = z_eval.evaluate(
        models,
        policy=conf.data.policy,
        precision=conf.model.precision,
    )
    if not run_posthoc:
        return row

    steps = conf.measure.posthoc_steps if posthoc_steps is None else posthoc_steps
    batch = conf.measure.posthoc_batch if posthoc_batch is None else posthoc_batch
    is_s1 = z_eval.stage == "s1"
    clip_len = (
        min(conf.data.static_steps, conf.measure.eval_clip_len)
        if is_s1
        else conf.measure.eval_clip_len
    )
    clip_len = max(2, clip_len)
    read_len = 1 if is_s1 else clip_len
    n_tr = min(256, sum(len(s) // read_len for s in train_sources))
    n_ev = min(64, len(eval_source) // read_len)
    if n_tr < 1 or n_ev < 1:
        return row

    tr_data = _collect_posthoc_samples(
        models,
        train_sources,
        policy=conf.data.policy,
        precision=conf.model.precision,
        n_clips=n_tr,
        clip_len=clip_len,
        static_frame=is_s1,
        out_size=conf.data.out_size,
        retention_radius=conf.data.retention_radius,
        cutoff_radius=conf.data.cutoff_radius,
        seed=EVAL_SEED + 10,
        ref_vae=ref_vae,
    )
    ev_data = _collect_posthoc_samples(
        models,
        [eval_source],
        policy=conf.data.policy,
        precision=conf.model.precision,
        n_clips=n_ev,
        clip_len=clip_len,
        static_frame=is_s1,
        out_size=conf.data.out_size,
        retention_radius=conf.data.retention_radius,
        cutoff_radius=conf.data.cutoff_radius,
        seed=EVAL_SEED + 20,
        ref_vae=ref_vae,
    )

    # 1. Fixed-target cross-prediction (ActionPredictor -> own VAE & ref VAE)
    ridge_own = fit_tokenwise_ridge(tr_data["e_pred_q"], tr_data["y_own_q"])
    pred_own = apply_tokenwise_ridge(ridge_own, ev_data["e_pred_q"])
    tgt_own = ev_data["y_own_q"]
    var_own = float(
        (tgt_own - tgt_own.mean(dim=0, keepdim=True)).square().mean().clamp(min=1e-12)
    )
    row["fixed_val_rel"] = float((pred_own - tgt_own).square().mean()) / var_own

    if ref_vae is not None:
        ridge_ref = fit_tokenwise_ridge(tr_data["e_pred_q"], tr_data["y_ref_q"])
        pred_ref = apply_tokenwise_ridge(ridge_ref, ev_data["e_pred_q"])
        tgt_ref = ev_data["y_ref_q"]
        var_ref = float(
            (tgt_ref - tgt_ref.mean(dim=0, keepdim=True))
            .square()
            .mean()
            .clamp(min=1e-12)
        )
        row["ref_fixed_val_rel"] = float((pred_ref - tgt_ref).square().mean()) / var_ref

    # 2. GlimpseDecoder (E_t -> o_t)
    dev = models.vae.log_sigma.device
    g_dec = fit_glimpse_decoder(
        tr_data["e_ctx"].to(dev),
        tr_data["o_ctx"].to(dev),
        steps=steps,
        batch=batch,
        seed=conf.seed + 3,
    )
    with torch.no_grad():
        g_pred = torch.cat(
            [
                g_dec(chunk.to(dev)).clamp(0.0, 1.0).cpu()
                for chunk in ev_data["e_ctx"].split(64)
            ],
            dim=0,
        )
    g_tgt = ev_data["o_ctx"].float() / 255.0
    g_mse = float((g_pred - g_tgt).square().mean())
    g_var = float(
        (g_tgt - g_tgt.mean(0, keepdim=True)).square().mean().clamp(min=1e-12)
    )
    row["glimpse_mse"] = g_mse
    row["glimpse_val_rel"] = g_mse / g_var
    _save_glimpse_png(
        out_dir / "glimpse_recon.png",
        models.vae,
        g_dec,
        ev_data["e_ctx"],
        ev_data["o_ctx"],
    )

    # 3. SceneDecoder (b_t -> squash-resized full frame)
    s_dec = fit_scene_decoder(
        tr_data["b_final"].to(dev),
        tr_data["frames_final"],
        steps=steps,
        batch=batch,
        seed=conf.seed + 4,
    )
    s_mse, s_rel, s_tgt, s_pred = _eval_scene_decoder(
        s_dec, ev_data["b_final"].to(dev), ev_data["frames_final"]
    )
    row["scene_mse"] = s_mse
    row["scene_val_rel"] = s_rel
    _save_scene_png(out_dir / "scene_recon.png", s_tgt, s_pred)
    return row


def _load_ref_vae(conf: SaccadeConf, ref_vae_ckpt: Path | None) -> PatchVAE | None:
    if ref_vae_ckpt is None:
        return None
    tree = torch.load(ref_vae_ckpt, map_location="cpu", weights_only=True)
    ref_vae = build_vae(
        seed=conf.seed,
        device=conf.device,
        patch=conf.model.vae_patch,
        channels=conf.model.vae_channels,
        width=conf.model.vae_width,
    )
    saved = tree["modules"]["vae"] if "modules" in tree else tree
    ref_vae.load_state_dict(saved)
    return ref_vae


def posthoc_run(
    run_dir: Path,
    *,
    root: Path | None = None,
    out: Path | None = None,
    ckpt_path: Path | None = None,
    ref_vae_ckpt: Path | None = None,
    posthoc_steps: int | None = None,
    posthoc_batch: int | None = None,
) -> Path:
    """Evaluate checkpoints of ``run_dir`` into ``out`` (default ``run_dir / 'posthoc'``)."""
    cfg_raw = yaml.safe_load((run_dir / "config.yaml").read_text())
    conf = from_dict(cfg_raw)
    configure_determinism(conf.device)

    out_dir = run_dir / "posthoc" if out is None else out
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_sources, ev_source = _open_sources_for_eval(conf, root=root)
    ref_path = (
        Path(conf.measure.ref_vae_ckpt)
        if ref_vae_ckpt is None and conf.measure.ref_vae_ckpt
        else ref_vae_ckpt
    )
    ref_vae = _load_ref_vae(conf, ref_path)

    if ckpt_path is not None:
        ckpts = [ckpt_path]
    else:
        ckpts = sorted((run_dir / "ckpt").glob("*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints found under {run_dir / 'ckpt'}")

    rows: list[dict[str, Any]] = []
    for path in ckpts:
        models = build_models(conf)
        header = ckpt.load_eval(path, models.modules())
        tag = path.stem
        row = evaluate_checkpoint(
            conf,
            models,
            train_sources=tr_sources,
            eval_source=ev_source,
            out_dir=out_dir / tag,
            ref_vae=ref_vae,
            posthoc_steps=posthoc_steps,
            posthoc_batch=posthoc_batch,
            run_posthoc=True,
        )
        rows.append(
            {"t": header["t"], "frame": header["frame"], "ckpt": path.name, **row}
        )

    evals_path = out_dir / "evals.jsonl"
    evals_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_json(
        out_dir / "summary.json",
        {"ckpts": [p.name for p in ckpts], "rows": rows},
    )
    return out_dir


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point: ``python -m exp.saccade.eval <run_dir> [...]``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--root", type=Path, help="Prepared Walking Tours root")
    parser.add_argument(
        "--out", type=Path, help="Output directory (default: run_dir/posthoc)"
    )
    parser.add_argument("--ckpt", type=Path, help="Evaluate a single checkpoint file")
    parser.add_argument(
        "--ref-vae", type=Path, help="Frozen reference Stage-1 VAE ckpt"
    )
    parser.add_argument("--fit-steps", type=int, help="Posthoc decoder training steps")
    parser.add_argument("--fit-batch", type=int, help="Posthoc decoder batch size")
    args = parser.parse_args(argv)
    return posthoc_run(
        args.run_dir,
        root=args.root,
        out=args.out,
        ckpt_path=args.ckpt,
        ref_vae_ckpt=args.ref_vae,
        posthoc_steps=args.fit_steps,
        posthoc_batch=args.fit_batch,
    )


if __name__ == "__main__":
    main()
