"""Evaluation protocol, Layer 1 baselines, 3-axis decomposition, and posthoc
probes/decoders (``fixed_target``, ``GlimpseDecoder``, ``SceneDecoder``) for
``exp/saccade``.

Supports both real 480p Walking Tours (``Zurich`` held-out, training videos
for posthoc fitting) and ``SyntheticVideoSource`` for deterministic CPU tests.
Never imports ``exp.vision`` or ``torch.optim``.
"""

import argparse
import dataclasses
import json
import math
from collections.abc import Sequence
from contextlib import nullcontext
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
from exp.lib.optim import StepAdamW, adam
from exp.lib.png import tile, write_png
from exp.lib.provenance import configure_determinism
from exp.lib.rundir import write_json
from exp.saccade.compose import from_dict
from exp.saccade.data import (
    SyntheticVideoSource,
    VideoFrameSource,
    div2k_data_root,
    eval_clip_starts,
    lsdir_data_root,
    open_video_source,
    tours_data_root,
    train_videos,
)
from exp.saccade.fovea import action_to_focus, focus_resize_multi
from exp.saccade.pa import (
    PA_GRID,
    PAEncoder,
    PAPredictor,
    build_pa,
    draw_spatial_rect_masks,
    draw_spatial_rect_masks_gpu,
    encode_full,
    pa_terms,
)
from exp.saccade.policies import make_policy
from exp.saccade.schema import DataConf, LsdirDataConf, MeasureConf, SaccadeConf
from exp.saccade.stream import CUTOFF_RADIUS, OUT_SIZE, RETENTION_RADIUS
from exp.saccade.vae import PatchVAE, build_vae, merge, unmerge
from exp.saccade.world_model import (
    MEM_GRID,
    ActionPredictor,
    CausalWindowViT,
    SpatialSlotMinGRU,
    StatefulMinGRUStack,
    WorldModel,
    _init_mingru_stack,
    _init_window_vit,
)

__all__ = [
    "EVAL_CTX_SEED",
    "EVAL_SEED",
    "ORACLE_MODES",
    "GlimpseDecoder",
    "S1EvalSet",
    "S2EvalSet",
    "SaccadeModels",
    "SceneDecoder",
    "SceneRidge",
    "TokenwiseRidge",
    "ZurichEvalSet",
    "apply_tokenwise_ridge",
    "build_models",
    "build_s1_eval_set",
    "build_s2_eval_set",
    "evaluate_checkpoint",
    "evaluate_pretrain_pa",
    "evaluate_scene_decoder_oracle",
    "fit_glimpse_decoder",
    "fit_scene_decoder",
    "fit_scene_ridge",
    "fit_tokenwise_ridge",
    "main",
    "posthoc_run",
]

EVAL_SEED = 4242
EVAL_CTX_SEED = 101
ORACLE_MODES = ("vae", "pa", "pa_raw")
_INTERCEPT_EPS = 1e-12
_PRETRAIN_STD_R = 32.0
_PRETRAIN_STD_BIG_R = 720.0
_DECODER_LR = 3e-4
_NEAR_THRESHOLD = 0.3
_FAR_THRESHOLD = 0.5
_MAX_PNG_SHOWN = 8
_WARP_BATCH = 32
_SCENE_RIDGES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)


@dataclass
class SaccadeModels:
    """Container holding all 3 stages of ``exp/saccade`` modules."""

    vae: PatchVAE
    pa_encoder: PAEncoder | None
    pa_predictor: PAPredictor | None
    world_model: WorldModel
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
        wm: WorldModel
        if m.backbone == "mingru":
            wm = StatefulMinGRUStack(
                d_in_pa=d_in_pa,
                grid=PA_GRID,
                entry_channels=m.wm_entry_channels,
                d_model=m.d_belief,
                layers=m.wm_layers,
                entry_mlp=m.wm_entry_mlp,
                entry_hidden=m.wm_entry_hidden,
                pre_norm=m.wm_pre_norm,
            )
            if m.wm_entry_mlp or m.wm_pre_norm:
                _init_mingru_stack(wm, param=m.param)
            slot_dim: int | None = None
            mem_grid = MEM_GRID
        elif m.backbone == "spatial_slot":
            wm = SpatialSlotMinGRU(
                d_in_pa=d_in_pa,
                grid=PA_GRID,
                entry_channels=m.wm_entry_channels,
                mem_grid=m.wm_mem_grid,
                d_slot=m.wm_d_slot,
                slot_sigma=m.wm_slot_sigma,
                entry_hidden=m.wm_entry_hidden,
                layers=m.wm_layers,
            )
            slot_dim = m.wm_d_slot
            mem_grid = m.wm_mem_grid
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
            slot_dim = None
            mem_grid = MEM_GRID
        torch.manual_seed(s + 3)
        act_pred = ActionPredictor(
            d_belief=m.d_belief,
            width=m.act_pred_width,
            heads=m.act_pred_heads,
            depth=m.act_pred_depth,
            target_dim=d_in_pa,
            grid=PA_GRID,
            mem_grid=mem_grid,
            slot_dim=slot_dim,
            param=m.param,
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
    batch_size: int = _WARP_BATCH,
    device: torch.device | str | None = None,
) -> Tensor:
    """Warp ``frames_u8`` ``(N, 3, H, W)`` at ``actions`` ``(N, 2)`` or ``(N, K, 2)``
    into uint8 ``(N, 3, S, S)`` or ``(N, K, 3, S, S)`` in slices of at most
    ``batch_size`` source frames on ``device`` (defaulting to ``frames_u8.device``).
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    n, _, h, w = frames_u8.shape
    if actions.ndim not in (2, 3) or actions.shape[0] != n or actions.shape[-1] != 2:
        raise ValueError(
            f"actions must have shape ({n}, 2) or ({n}, K, 2), got {tuple(actions.shape)}"
        )
    dev = frames_u8.device if device is None else torch.device(device)
    is_single = actions.ndim == 2
    if n == 0:
        out_shape = (
            (0, 3, out_size, out_size)
            if is_single
            else (0, actions.shape[1], 3, out_size, out_size)
        )
        return torch.empty(out_shape, dtype=torch.uint8, device=dev)
    chunks: list[Tensor] = []
    for i in range(0, n, batch_size):
        f_chunk = frames_u8[i : i + batch_size].to(device=dev, dtype=torch.float32)
        f_chunk.div_(255.0)
        a_chunk = actions[i : i + batch_size].to(device=dev, dtype=torch.float32)
        focus = action_to_focus(a_chunk, (w, h))
        focus_multi = focus[:, None, :] if is_single else focus
        warped = focus_resize_multi(
            f_chunk,
            focus_multi,
            retention_radius=retention_radius,
            cutoff_radius=cutoff_radius,
            out_size=(out_size, out_size),
            decay_rate=None,
        )
        if is_single:
            warped = warped.squeeze(1)
        chunks.append((warped * 255.0).round().clamp(0, 255).to(torch.uint8))
    return torch.cat(chunks, dim=0)


def _warp_indexed(
    frames_u8: Tensor,
    frame_indices: Tensor,
    actions: Tensor,
    *,
    out_size: int = OUT_SIZE[0],
    retention_radius: float = RETENTION_RADIUS,
    cutoff_radius: float = CUTOFF_RADIUS,
    batch_size: int = _WARP_BATCH,
    device: torch.device | str | None = None,
) -> Tensor:
    """Warp ``frames_u8[frame_indices]`` at ``actions`` in slices of ``<= batch_size``."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    n = int(frame_indices.shape[0])
    dev = frames_u8.device if device is None else torch.device(device)
    if n == 0:
        return torch.empty((0, 3, out_size, out_size), dtype=torch.uint8, device=dev)
    chunks: list[Tensor] = []
    for i in range(0, n, batch_size):
        idx = frame_indices[i : i + batch_size]
        chunks.append(
            _warp_glimpses(
                frames_u8[idx],
                actions[i : i + batch_size],
                out_size=out_size,
                retention_radius=retention_radius,
                cutoff_radius=cutoff_radius,
                batch_size=batch_size,
                device=dev,
            )
        )
    return torch.cat(chunks, dim=0)


def _squash_frames(frames: Tensor, *, size: int = OUT_SIZE[0]) -> Tensor:
    """Area-resize full ``(N, 3, H, W)`` frames to float ``[0, 1]`` ``(N, 3, size, size)``."""
    f = frames.float() / 255.0 if frames.dtype == torch.uint8 else frames.float()
    if f.shape[-2:] == (size, size):
        return f
    return F.interpolate(f, size=(size, size), mode="area")


def _squash_frames_double(frames: Tensor, *, size: int = OUT_SIZE[0]) -> Tensor:
    """Area-resize ``(N, 3, H, W)`` frames to float64 ``[0, 1]`` ``(N, 3, size, size)``."""
    f = frames.double() / 255.0 if frames.dtype == torch.uint8 else frames.double()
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


def _safe_effective_rank(x: Tensor) -> float:
    """Compute ``effective_rank(x.cpu())``, returning ``nan`` on non-finite inputs."""
    if not bool(torch.isfinite(x).all()):
        return math.nan
    return effective_rank(x.cpu()) if x.shape[0] > 1 else 1.0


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
        "pa_rank": _safe_effective_rank(e_pooled),
    }


def _run_wm_sequences(
    wm: WorldModel,
    e_seq: Tensor,
    a_seq: Tensor,
    *,
    chunk_size: int = 16,
) -> tuple[Tensor, list[tuple[Tensor, ...]] | None]:
    """Run ``wm`` over ``(B, T, 64, d_in)`` with segment reset at ``t=0``.

    For recurrent minGRU backbones, also returns per-step recurrent states AFTER
    each step ``t`` (so step ``t``'s input state is ``step_states[t - 1]``).
    For ``CausalWindowViT``, chunks along the batch dimension by ``chunk_size``
    to bound peak ``forward_windows`` memory when ``B * T * W`` is large.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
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
    if isinstance(wm, SpatialSlotMinGRU):
        states = wm.init_state(b, device=e_seq.device, dtype=e_seq.dtype)
        z_seq, w_seq = wm.encode_inputs(e_seq, a_seq)
        b_list = []
        step_states = []
        for t in range(length):
            bt, states = wm.step_forward(
                (z_seq[:, t], w_seq[:, t]), states, reset=resets[:, t]
            )
            b_list.append(bt)
            step_states.append(states)
        return torch.stack(b_list, dim=1), step_states

    chunks: list[Tensor] = []
    for start in range(0, b, chunk_size):
        end = min(start + chunk_size, b)
        seg_ids = torch.zeros(
            end - start, length, dtype=torch.long, device=e_seq.device
        )
        chunks.append(
            wm.forward_windows(
                e_seq[start:end],
                a_seq[start:end],
                prefix_len=0,
                segment_ids=seg_ids,
            )
        )
    return torch.cat(chunks, dim=0), None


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
        o_ctx = _warp_glimpses(
            self.frames,
            a_ctx,
            out_size=self.out_size,
            retention_radius=self.retention_radius,
            cutoff_radius=self.cutoff_radius,
            device=dev,
        )  # (N_f, max_d, 3, S, S)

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
        metrics["wm_rank"] = _safe_effective_rank(wm_feats)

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
    q_idx = torch.arange(n_frames).repeat_interleave(n_queries)
    o_q = _warp_indexed(
        frames,
        q_idx,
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
            b_t, _ = wm.step_forward(
                wm.encode_inputs(e_probe_t, a_probe_t), prev_states, reset=reset
            )
            return b_t
        if isinstance(wm, SpatialSlotMinGRU):
            assert step_states is not None
            n = e_ctx.shape[0]
            prev_states = (
                wm.init_state(n, device=e_ctx.device, dtype=e_ctx.dtype)
                if t == 0
                else step_states[t - 1]
            )
            reset = torch.full((n,), t == 0, dtype=torch.bool, device=e_ctx.device)
            b_t, _ = wm.step_forward(
                wm.encode_inputs(e_probe_t, a_probe_t), prev_states, reset=reset
            )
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
            device=dev,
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
        metrics["wm_rank"] = _safe_effective_rank(wm_feats)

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
                    a_own,
                    out_size=self.out_size,
                    retention_radius=self.retention_radius,
                    cutoff_radius=self.cutoff_radius,
                    device=dev,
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

    # Precompute spatial, probe, future, and simultaneous target glimpses without expanding 720p clips.
    clips_flat = clips.reshape(n_clips * clip_len, *clips.shape[2:])
    c_grid = torch.arange(n_clips, dtype=torch.long)[:, None, None]
    p_t = torch.tensor(valid_probes, dtype=torch.long)[None, :, None]
    sp_idx = (c_grid * clip_len + p_t).expand(n_clips, n_p, q_spatial).reshape(-1)
    spatial_obs = _warp_indexed(
        clips_flat,
        sp_idx,
        spatial_actions.reshape(-1, 2),
        out_size=out_size,
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
    ).reshape(n_clips, n_p, q_spatial, 3, out_size, out_size)

    # Precompute shared probe glimpses at t and future probe glimpses at min(t + d, L - 1).
    pr_idx = (c_grid[:, :, 0] * clip_len + p_t[:, :, 0]).reshape(-1)
    probe_obs_t = _warp_indexed(
        clips_flat,
        pr_idx,
        probe_actions.reshape(-1, 2),
        out_size=out_size,
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
    ).reshape(n_clips, n_p, 3, out_size, out_size)

    fut_t = torch.tensor(
        [[min(t + d, clip_len - 1) for d in valid_deltas] for t in valid_probes],
        dtype=torch.long,
    )[None, :, :]
    fut_idx = (c_grid * clip_len + fut_t).reshape(-1)
    probe_fut_actions = probe_actions[:, :, None, :].expand(n_clips, n_p, n_d, 2)
    fixed_future_obs = _warp_indexed(
        clips_flat,
        fut_idx,
        probe_fut_actions.reshape(-1, 2),
        out_size=out_size,
        retention_radius=retention_radius,
        cutoff_radius=cutoff_radius,
    ).reshape(n_clips, n_p, n_d, 3, out_size, out_size)

    sim_idx = (
        (c_grid[:, :, :, None] * clip_len + fut_t[:, :, :, None])
        .expand(n_clips, n_p, n_d, q_simul)
        .reshape(-1)
    )
    simul_obs = _warp_indexed(
        clips_flat,
        sim_idx,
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
            clip_len = (
                min(conf.data.static_steps, conf.measure.eval_clip_len)
                if conf.data.static_steps > 1
                else conf.measure.eval_clip_len
            )
            clip_len = max(1, clip_len)
            depths = [
                int(d) for d in conf.measure.eval_depths if 1 <= int(d) <= clip_len
            ]
            if not depths:
                depths = [clip_len]
            s1 = build_s1_eval_set(
                eval_source,
                n_frames=conf.measure.eval_n_frames,
                n_queries=conf.measure.eval_n_queries,
                depths=depths,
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

    def predict(self, x: Tensor, *, chunk_size: int = 512) -> Tensor:
        """Apply fitted tokenwise linear projection to ``x`` ``(N, T, D_in)`` in chunks."""
        n = x.shape[0]
        if n == 0:
            return torch.empty(
                (0, self.weight.shape[0], self.weight.shape[2]),
                dtype=x.dtype,
                device=x.device,
            )
        preds: list[Tensor] = []
        for i in range(0, n, chunk_size):
            xd = x[i : i + chunk_size].double()
            z = (xd - self.mean.to(xd.device)) / self.std.to(xd.device)
            ones = torch.ones(*z.shape[:-1], 1, dtype=torch.float64, device=z.device)
            aug = torch.cat([z, ones], dim=-1)  # (C, T, D_in + 1)
            out = torch.einsum("ctk,tkd->ctd", aug, self.weight.to(z.device))
            preds.append(out.to(x.dtype))
        return torch.cat(preds, dim=0)


def _tokenwise_mean_std(
    x: Tensor,
    indices: Tensor | None,
    *,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Compute per-token float64 ``(mean, std)`` in two chunked passes."""
    _, t_tok, d_in = x.shape
    count = int(x.shape[0]) if indices is None else int(indices.numel())
    sum_x = torch.zeros((1, t_tok, d_in), dtype=torch.float64)
    for i in range(0, count, chunk_size):
        idx = (
            slice(i, min(i + chunk_size, count))
            if indices is None
            else indices[i : i + chunk_size]
        )
        sum_x += x[idx].detach().double().cpu().sum(dim=0, keepdim=True)
    mean = sum_x / max(count, 1)

    sq_diff = torch.zeros((1, t_tok, d_in), dtype=torch.float64)
    for i in range(0, count, chunk_size):
        idx = (
            slice(i, min(i + chunk_size, count))
            if indices is None
            else indices[i : i + chunk_size]
        )
        xc = x[idx].detach().double().cpu()
        sq_diff += (xc - mean).square().sum(dim=0, keepdim=True)
    std = (sq_diff / max(count, 1)).sqrt().clamp(min=1e-8)
    return mean, std


def _accumulate_tokenwise_ridge(
    x: Tensor,
    y: Tensor,
    indices: Tensor | None,
    mean: Tensor,
    std: Tensor,
    *,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Accumulate ``xtx: (T, D+1, D+1)`` and ``xty: (T, D+1, K)`` in float64 chunks."""
    _, t_tok, d_in = x.shape
    k_out = y.shape[2]
    d1 = d_in + 1
    count = int(x.shape[0]) if indices is None else int(indices.numel())
    xtx = torch.zeros((t_tok, d1, d1), dtype=torch.float64)
    xty = torch.zeros((t_tok, d1, k_out), dtype=torch.float64)
    for i in range(0, count, chunk_size):
        idx = (
            slice(i, min(i + chunk_size, count))
            if indices is None
            else indices[i : i + chunk_size]
        )
        xc = x[idx].detach().double().cpu()
        yc = y[idx].detach().double().cpu()
        z = (xc - mean) / std
        ones = torch.ones((z.shape[0], t_tok, 1), dtype=torch.float64)
        aug = torch.cat([z, ones], dim=-1).transpose(0, 1)  # (T, C, D+1)
        yt = yc.transpose(0, 1)  # (T, C, K)
        xtx += torch.bmm(aug.transpose(1, 2), aug)
        xty += torch.bmm(aug.transpose(1, 2), yt)
    return xtx, xty


def _solve_tokenwise_from_gram(
    xtx: Tensor, xty: Tensor, n_rows: int, alpha: float
) -> Tensor:
    """Solve ``(xtx + reg) W = xty`` per token in float64."""
    d1 = xtx.shape[-1]
    eye = torch.eye(d1, dtype=torch.float64)
    eye[-1, -1] = 1e-12  # no ridge penalty on intercept, guard singular N=1
    reg = (alpha * max(n_rows, 1)) * eye[None]
    return torch.linalg.solve(xtx + reg, xty)


def _eval_tokenwise_ridge_mse(
    x: Tensor,
    y: Tensor,
    indices: Tensor,
    mean: Tensor,
    std: Tensor,
    weight: Tensor,
    *,
    chunk_size: int,
) -> float:
    """Evaluate tokenwise ridge MSE over ``indices`` in float64 chunks."""
    count = int(indices.numel())
    t_tok = x.shape[1]
    sq_sum = 0.0
    n_elems = 0
    for i in range(0, count, chunk_size):
        idx = indices[i : i + chunk_size]
        xc = x[idx].detach().double().cpu()
        yc = y[idx].detach().double().cpu()
        z = (xc - mean) / std
        ones = torch.ones((z.shape[0], t_tok, 1), dtype=torch.float64)
        aug = torch.cat([z, ones], dim=-1)  # (C, T, D+1)
        pred = torch.einsum("ctd,tdk->ctk", aug, weight)
        sq_sum += float((pred - yc).square().sum())
        n_elems += yc.numel()
    return sq_sum / max(n_elems, 1)


def fit_tokenwise_ridge(
    pred_train: Tensor,
    target_train: Tensor,
    *,
    alphas: Sequence[float] = PROBE_RIDGES,
    chunk_size: int = 512,
) -> TokenwiseRidge:
    """Fit per-token ridge regression mapping ``ActionPredictor`` outputs
    ``(N, 64, D_in)`` to Stage 1 VAE latents ``(N, 64, D_out)``.

    Accumulates sufficient statistics in float64 chunks of at most ``chunk_size``
    rows so peak CPU memory stays bounded even for large ``N`` and ``D_in``.
    Never fitted on held-out evaluation data; selects ``alpha`` on an 80/20
    split of ``pred_train`` when ``N >= 5`` and refits on all training rows.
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
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    alpha_list = list(alphas)
    if not alpha_list:
        raise ValueError("alphas must contain at least one penalty value")

    n = int(pred_train.shape[0])
    best_alpha = alpha_list[0]
    if n >= 5 and len(alpha_list) > 1:
        cut = max(1, (n * 4) // 5)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
        fit_i, val_i = perm[:cut], perm[cut:]
        mean_tr, std_tr = _tokenwise_mean_std(pred_train, fit_i, chunk_size=chunk_size)
        xtx_tr, xty_tr = _accumulate_tokenwise_ridge(
            pred_train, target_train, fit_i, mean_tr, std_tr, chunk_size=chunk_size
        )
        n_fit = int(fit_i.numel())
        best_err = math.inf
        for alpha in alpha_list:
            w = _solve_tokenwise_from_gram(xtx_tr, xty_tr, n_fit, alpha)
            err = _eval_tokenwise_ridge_mse(
                pred_train,
                target_train,
                val_i,
                mean_tr,
                std_tr,
                w,
                chunk_size=chunk_size,
            )
            if err < best_err:
                best_err = err
                best_alpha = alpha
        del xtx_tr, xty_tr

    mean, std = _tokenwise_mean_std(pred_train, None, chunk_size=chunk_size)
    xtx_all, xty_all = _accumulate_tokenwise_ridge(
        pred_train, target_train, None, mean, std, chunk_size=chunk_size
    )
    weight = _solve_tokenwise_from_gram(xtx_all, xty_all, n, best_alpha)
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
        self.val_rel_internal: float | None = None
        self.register_buffer("_b_mean", torch.zeros(1, d_belief), persistent=False)
        self.register_buffer("_b_sd", torch.ones(1, d_belief), persistent=False)
        self._b_mean: Tensor
        self._b_sd: Tensor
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


def _split_clip_ids(
    n_clips: int, *, val_frac: float, seed: int = EVAL_SEED + 30
) -> tuple[Tensor, Tensor | None]:
    """Split ``0..n_clips-1`` deterministically into ``(train_ids, val_ids)``."""
    all_ids = torch.arange(n_clips, dtype=torch.long)
    if n_clips < 10 or val_frac <= 0.0:
        return all_ids, None
    n_val = max(1, min(n_clips - 1, round(n_clips * val_frac)))
    perm = torch.randperm(n_clips, generator=torch.Generator().manual_seed(seed))
    return perm[n_val:], perm[:n_val]


def _resolve_clip_ids(n_samples: int, n_clips: int, clip_ids: Tensor | None) -> Tensor:
    """Validate or construct ``(n_samples,)`` clip indices into ``[0, n_clips)``."""
    if clip_ids is None:
        if n_samples != n_clips:
            raise ValueError(
                f"b_train ({n_samples}) and frames_train_u8 ({n_clips}) must have the "
                "same length when clip_ids is None"
            )
        return torch.arange(n_clips, dtype=torch.long)
    c_ids = clip_ids.detach().long().cpu()
    if c_ids.shape != (n_samples,):
        raise ValueError(
            f"clip_ids must have shape ({n_samples},), got {tuple(c_ids.shape)}"
        )
    if n_samples > 0 and (int(c_ids.min()) < 0 or int(c_ids.max()) >= n_clips):
        raise ValueError(
            f"clip_ids values must lie in [0, {n_clips}), got "
            f"[{int(c_ids.min())}, {int(c_ids.max())}]"
        )
    return c_ids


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
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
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
    weight_decay: float = 1e-2,
    val_frac: float = 0.1,
    clip_ids: Tensor | None = None,
    out_size: int = OUT_SIZE[0],
    seed: int = 0,
    split_seed: int = EVAL_SEED + 30,
) -> SceneDecoder:
    """Fit ``SceneDecoder`` on frozen beliefs ``b_train`` ``(N, D)`` -> squash-resized
    ``frames_train_u8`` ``(N_clips, 3, H, W)`` with leak-free internal clip split,
    ``StepAdamW`` weight decay, cosine schedule, and deep-cloned early stopping."""
    if b_train.ndim != 2:
        raise ValueError(f"b_train must be 2-D (N, D), got {tuple(b_train.shape)}")
    if steps < 1 or batch < 1:
        raise ValueError(f"steps and batch must be >= 1, got {steps}, {batch}")

    n_samples, d_belief = b_train.shape
    n_clips = int(frames_train_u8.shape[0])
    c_ids = _resolve_clip_ids(n_samples, n_clips, clip_ids)
    tr_clips, va_clips = _split_clip_ids(n_clips, val_frac=val_frac, seed=split_seed)
    is_tr = torch.zeros(n_clips, dtype=torch.bool)
    is_tr[tr_clips] = True
    tr_mask = is_tr[c_ids]
    va_mask = ~tr_mask
    if not bool(tr_mask.any()):
        tr_mask = torch.ones(n_samples, dtype=torch.bool)
        va_mask = ~tr_mask
        va_clips = None

    dev = b_train.device
    b_tr_raw = b_train[tr_mask].detach().float().cpu()
    mean = b_tr_raw.mean(0, keepdim=True)
    sd_raw = b_tr_raw.std(0, unbiased=False, keepdim=True)
    sd = torch.where(sd_raw > 1e-6, sd_raw, torch.ones_like(sd_raw))
    b_tr_std = ((b_tr_raw - mean) / sd).to(dev)
    tr_c_ids = c_ids[tr_mask]

    targets_all = _squash_frames(frames_train_u8, size=out_size).cpu()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        dec = SceneDecoder(d_belief=d_belief).to(dev)
    params = list(dec.parameters())
    warmup = min(100, steps // 10)
    opt = StepAdamW(
        lr=lr,
        weight_decay=weight_decay,
        warmup_steps=warmup,
        decay="cosine",
        decay_steps=steps,
        clip=1.0,
    ).bind(params)

    has_val = va_clips is not None and bool(va_mask.any())
    b_va_std = (
        ((b_train[va_mask].detach().float().cpu() - mean) / sd).to(dev)
        if has_val
        else None
    )
    va_c_ids = c_ids[va_mask] if has_val else None
    eval_every = max(1, min(max(50, steps // 30), max(1, steps // 4)))
    best_val_mse = math.inf
    best_state: dict[str, Tensor] | None = None

    gen = torch.Generator().manual_seed(seed)
    n_tr = b_tr_std.shape[0]
    bs = min(batch, n_tr)
    for step in range(1, steps + 1):
        idx_cpu = torch.randint(n_tr, (bs,), generator=gen)
        x_b = b_tr_std[idx_cpu.to(dev)]
        y_b = targets_all[tr_c_ids[idx_cpu]].to(dev)
        with torch.enable_grad():
            pred = dec(x_b)
            loss = (pred - y_b).square().mean()
            grads = torch.autograd.grad(loss, params)
        opt.step_(grads, 1.0)

        if (
            b_va_std is not None
            and va_c_ids is not None
            and (step % eval_every == 0 or step == steps)
        ):
            sq_sum = 0.0
            n_elems = 0
            with torch.no_grad():
                for v0 in range(0, b_va_std.shape[0], 64):
                    v_pred = dec(b_va_std[v0 : v0 + 64])
                    v_tgt = targets_all[va_c_ids[v0 : v0 + 64]].to(dev)
                    sq_sum += float((v_pred - v_tgt).square().double().sum())
                    n_elems += v_tgt.numel()
            val_mse = sq_sum / max(n_elems, 1)
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_state = {
                    k: v.detach().clone() for k, v in dec.state_dict().items()
                }

    if best_state is not None:
        dec.load_state_dict(best_state)
    dec.register_buffer("_b_mean", mean.to(dev), persistent=False)
    dec.register_buffer("_b_sd", sd.to(dev), persistent=False)

    if b_va_std is not None and va_c_ids is not None and va_clips is not None:
        with torch.no_grad():
            va_preds = torch.cat(
                [dec(c).clamp(0.0, 1.0).cpu() for c in b_va_std.split(64)], dim=0
            )
        va_tgts = targets_all[va_c_ids]
        va_mse = float((va_preds - va_tgts).square().mean())
        ref_mean = (
            va_tgts.mean(0, keepdim=True) if len(va_clips) >= 2 else va_tgts.mean()
        )
        va_var = float((va_tgts - ref_mean).square().mean().clamp(min=1e-12))
        dec.val_rel_internal = va_mse / va_var
    return dec


def _eval_scene_decoder(
    dec: SceneDecoder,
    b_eval: Tensor,
    frames_eval_u8: Tensor,
    *,
    out_size: int = OUT_SIZE[0],
) -> tuple[float, float, Tensor, Tensor]:
    mean = getattr(dec, "_b_mean", None)
    sd = getattr(dec, "_b_sd", None)
    bf = b_eval.float()
    if isinstance(mean, Tensor) and isinstance(sd, Tensor):
        bf = (bf - mean.to(bf.device)) / sd.to(bf.device)
    with torch.no_grad():
        pred = torch.cat([dec(c).clamp(0.0, 1.0).cpu() for c in bf.split(64)], dim=0)
    tgt = _squash_frames(frames_eval_u8, size=out_size).cpu()
    mse = float((pred - tgt).square().mean())
    var_t = float((tgt - tgt.mean(0, keepdim=True)).square().mean().clamp(min=1e-12))
    return mse, mse / var_t, tgt, pred


@dataclass(frozen=True)
class SceneRidge:
    """Fitted float64 linear ridge map ``(N, D_belief) -> (N, 3, S, S)``."""

    mean: Tensor  # (1, D) float64
    std: Tensor  # (1, D) float64
    weight: Tensor  # (D + 1, P) float64
    alpha: float
    out_shape: tuple[int, int, int] = (3, OUT_SIZE[0], OUT_SIZE[0])
    val_rel_internal: float | None = None

    def predict(self, b: Tensor, *, chunk_size: int = 256) -> Tensor:
        """Apply fitted linear projection to ``b`` ``(N, D)`` -> ``(N, C, S, S)``."""
        n = b.shape[0]
        if n == 0:
            return torch.empty((0, *self.out_shape), dtype=b.dtype, device=b.device)
        preds: list[Tensor] = []
        for i in range(0, n, chunk_size):
            bd = b[i : i + chunk_size].detach().double().cpu()
            z = (bd - self.mean) / self.std
            ones = torch.ones((z.shape[0], 1), dtype=torch.float64)
            aug = torch.cat([z, ones], dim=-1)
            out = (aug @ self.weight).reshape(bd.shape[0], *self.out_shape)
            preds.append(out.to(dtype=b.dtype, device=b.device))
        return torch.cat(preds, dim=0)


def _scene_mean_std(
    b_train: Tensor,
    row_indices: Tensor | None,
    *,
    chunk_size: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Compute per-column float64 ``(mean, std)`` on ``device`` in two chunked passes."""
    d = b_train.shape[1]
    count = int(b_train.shape[0]) if row_indices is None else int(row_indices.numel())
    sum_x = torch.zeros((1, d), dtype=torch.float64, device=device)
    for i in range(0, count, chunk_size):
        idx = (
            slice(i, min(i + chunk_size, count))
            if row_indices is None
            else row_indices[i : i + chunk_size]
        )
        bd = b_train[idx].detach().to(device=device, dtype=torch.float64)
        sum_x += bd.sum(dim=0, keepdim=True)
    mean = sum_x / max(count, 1)

    sq_diff = torch.zeros((1, d), dtype=torch.float64, device=device)
    for i in range(0, count, chunk_size):
        idx = (
            slice(i, min(i + chunk_size, count))
            if row_indices is None
            else row_indices[i : i + chunk_size]
        )
        bd = b_train[idx].detach().to(device=device, dtype=torch.float64)
        sq_diff += (bd - mean).square().sum(dim=0, keepdim=True)
    std = (sq_diff / max(count, 1)).sqrt().clamp(min=1e-8)
    return mean, std


def _chunked_frame_var(
    frames_u8: Tensor,
    c_ids: Tensor,
    *,
    out_size: int,
    chunk_size: int,
    device: torch.device,
    per_pixel_mean: bool,
) -> tuple[float, float, int]:
    """Compute ``(var, y_sq_sum, n_elems)`` in float64 over ``frames_u8[c_ids]`` on ``device``."""
    n = int(c_ids.numel())
    sum_y = (
        torch.zeros((1, 3, out_size, out_size), dtype=torch.float64, device=device)
        if per_pixel_mean
        else torch.zeros((), dtype=torch.float64, device=device)
    )
    y_sq_sum = 0.0
    n_elems = 0
    for i in range(0, n, chunk_size):
        y_raw = frames_u8[c_ids[i : i + chunk_size]].to(
            device=device, non_blocking=(device.type == "cuda")
        )
        yf = _squash_frames_double(y_raw, size=out_size)
        if per_pixel_mean:
            sum_y += yf.sum(dim=0, keepdim=True)
        else:
            sum_y += yf.sum()
        y_sq_sum += float(yf.square().sum())
        n_elems += yf.numel()
    ref_mean = sum_y / max(n, 1) if per_pixel_mean else sum_y / max(n_elems, 1)

    sq_sum = 0.0
    for i in range(0, n, chunk_size):
        y_raw = frames_u8[c_ids[i : i + chunk_size]].to(
            device=device, non_blocking=(device.type == "cuda")
        )
        yf = _squash_frames_double(y_raw, size=out_size)
        sq_sum += float((yf - ref_mean).square().sum())
    return max(sq_sum / max(n_elems, 1), 1e-12), y_sq_sum, n_elems


def _accumulate_scene_ridge(
    b_train: Tensor,
    row_indices: Tensor | None,
    frames_u8: Tensor,
    c_ids_sub: Tensor,
    mean: Tensor,
    std: Tensor,
    *,
    out_size: int,
    chunk_size: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Accumulate ``X_aug^T X_aug`` and ``X_aug^T Y`` in float64 chunks on ``device``."""
    d = b_train.shape[1]
    p_dim = 3 * out_size * out_size
    count = int(b_train.shape[0]) if row_indices is None else int(row_indices.numel())
    xtx = torch.zeros((d + 1, d + 1), dtype=torch.float64, device=device)
    xty = torch.zeros((d + 1, p_dim), dtype=torch.float64, device=device)
    for i in range(0, count, chunk_size):
        idx = (
            slice(i, min(i + chunk_size, count))
            if row_indices is None
            else row_indices[i : i + chunk_size]
        )
        bd = b_train[idx].detach().to(device=device, dtype=torch.float64)
        z = (bd - mean) / std
        ones = torch.ones((z.shape[0], 1), dtype=torch.float64, device=device)
        aug = torch.cat([z, ones], dim=-1)
        y_raw = frames_u8[c_ids_sub[i : i + chunk_size]].to(
            device=device, non_blocking=(device.type == "cuda")
        )
        yf = _squash_frames_double(y_raw, size=out_size).reshape(z.shape[0], p_dim)
        xtx += aug.T @ aug
        xty += aug.T @ yf
    return xtx, xty


def _squash_clips_double_cpu(
    frames_u8: Tensor,
    *,
    out_size: int,
    chunk_size: int,
    device: torch.device,
) -> Tensor:
    """Squash-resize ``frames_u8`` ``(N_clips, 3, H, W)`` to CPU float64 ``(N_clips, P)``."""
    n_clips = int(frames_u8.shape[0])
    p_dim = 3 * out_size * out_size
    out = torch.empty((n_clips, p_dim), dtype=torch.float64, device="cpu")
    for i in range(0, n_clips, chunk_size):
        y_raw = frames_u8[i : i + chunk_size].to(
            device=device, non_blocking=(device.type == "cuda")
        )
        out[i : i + chunk_size] = (
            _squash_frames_double(y_raw, size=out_size).reshape(-1, p_dim).cpu()
        )
    return out


def _dual_gram_and_stats(
    b_train: Tensor,
    row_indices: Tensor | None,
    mean: Tensor,
    std: Tensor,
    *,
    chunk_size: int,
    device: torch.device,
    va_indices: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, float, Tensor | None]:
    """Compute float64 Dual Ridge Gram matrix ``G = Z_tilde Z_tilde^T`` and
    auxiliary cross-terms in bounded feature chunks without forming ``(D+1, D+1)``.

    Uses centered square-root projection ``P_0^{1/2} = (I - Q) + sqrt(p_0) Q``
    with ``p_0 = eps_0 / (N + eps_0)`` matching the Primal unpenalized intercept
    ``reg[-1, -1] = eps_0``.
    """
    d = int(b_train.shape[1])
    count = int(b_train.shape[0]) if row_indices is None else int(row_indices.numel())
    p0 = _INTERCEPT_EPS / (max(count, 1) + _INTERCEPT_EPS)
    c_center = 1.0 - math.sqrt(p0)

    idx_src = None if row_indices is None else row_indices.to(b_train.device)
    sum_z = torch.zeros((1, d), dtype=torch.float64, device=device)
    for i in range(0, count, chunk_size):
        idx = (
            slice(i, min(i + chunk_size, count))
            if idx_src is None
            else idx_src[i : i + chunk_size]
        )
        bd = b_train[idx].detach().to(device=device, dtype=torch.float64)
        sum_z += ((bd - mean) / std).sum(dim=0, keepdim=True)
    z_mean = sum_z / max(count, 1)

    d_chunk = min(d, max(1024, (64 * 1024 * 1024) // max(count * 8, 1)))
    g = torch.zeros((count, count), dtype=torch.float64, device=device)
    k_sum_z = torch.zeros((1, count), dtype=torch.float64, device=device)
    k_va_tr: Tensor | None = None
    idx_va_src: Tensor | None = None
    if va_indices is not None:
        n_va = int(va_indices.numel())
        k_va_tr = torch.zeros((n_va, count), dtype=torch.float64, device=device)
        idx_va_src = va_indices.to(b_train.device)

    for d0 in range(0, d, d_chunk):
        d1 = min(d0 + d_chunk, d)
        b_col = (
            (b_train[:, d0:d1] if idx_src is None else b_train[idx_src, d0:d1])
            .detach()
            .to(device=device, dtype=torch.float64)
        )
        z_col = (b_col - mean[:, d0:d1]) / std[:, d0:d1]
        z_tilde_col = z_col - c_center * z_mean[:, d0:d1]
        g.addmm_(z_tilde_col, z_tilde_col.T)
        k_sum_z.addmm_(sum_z[:, d0:d1], z_tilde_col.T)
        if k_va_tr is not None and idx_va_src is not None:
            b_va_col = (
                b_train[idx_va_src, d0:d1]
                .detach()
                .to(device=device, dtype=torch.float64)
            )
            z_va_col = (b_va_col - mean[:, d0:d1]) / std[:, d0:d1]
            k_va_tr.addmm_(z_va_col, z_tilde_col.T)

    return g, z_mean, k_sum_z, c_center, k_va_tr


def _fit_scene_ridge_dual(
    b_train: Tensor,
    frames_train_u8: Tensor,
    c_ids: Tensor,
    tr_mask: Tensor,
    va_mask: Tensor,
    va_clips: Tensor | None,
    *,
    alphas: Sequence[float],
    out_size: int,
    chunk_size: int,
    device: torch.device,
) -> SceneRidge:
    """Exact Dual solver for ``fit_scene_ridge`` when ``feat_dim > n_tr_rows``."""
    n_samples, d = b_train.shape
    p_dim = 3 * out_size * out_size
    y_clips_f64 = _squash_clips_double_cpu(
        frames_train_u8, out_size=out_size, chunk_size=chunk_size, device=device
    )

    best_alpha = alphas[0]
    val_rel_internal: float | None = None
    if va_clips is not None and bool(va_mask.any()) and len(alphas) > 1:
        tr_idx = torch.nonzero(tr_mask, as_tuple=False).squeeze(1)
        va_idx = torch.nonzero(va_mask, as_tuple=False).squeeze(1)
        c_tr = c_ids[tr_idx]
        c_va = c_ids[va_idx]
        n_tr_rows = int(tr_idx.numel())
        n_va_rows = int(va_idx.numel())

        mean_tr, std_tr = _scene_mean_std(
            b_train, tr_idx, chunk_size=chunk_size, device=device
        )
        g_tr, _, k_sum_z_tr, c_center_tr, k_va_tr = _dual_gram_and_stats(
            b_train,
            tr_idx,
            mean_tr,
            std_tr,
            chunk_size=chunk_size,
            device=device,
            va_indices=va_idx,
        )
        assert k_va_tr is not None
        va_var, _, n_va_elems = _chunked_frame_var(
            frames_train_u8,
            c_va,
            out_size=out_size,
            chunk_size=chunk_size,
            device=device,
            per_pixel_mean=len(va_clips) >= 2,
        )

        p_chunk = min(
            p_dim,
            max(1024, (64 * 1024 * 1024) // max(max(n_tr_rows, n_va_rows) * 8, 1)),
        )
        best_err = math.inf
        for alpha in alphas:
            m = g_tr.clone()
            m.diagonal().add_(alpha * max(n_tr_rows, 1))
            lu, piv = torch.linalg.lu_factor(m)
            del m
            sq_sum = 0.0
            for p0 in range(0, p_dim, p_chunk):
                p1 = min(p0 + p_chunk, p_dim)
                y_tr_p = y_clips_f64[c_tr, p0:p1].to(device=device)
                y_tr_sum_p = y_tr_p.sum(dim=0, keepdim=True)
                y_tilde_p = y_tr_p - c_center_tr * (y_tr_sum_p / max(n_tr_rows, 1))
                a_p = torch.linalg.lu_solve(lu, piv, y_tilde_p)
                b_p = (y_tr_sum_p - k_sum_z_tr @ a_p) / (n_tr_rows + _INTERCEPT_EPS)
                pred_va_p = k_va_tr @ a_p + b_p
                y_va_p = y_clips_f64[c_va, p0:p1].to(device=device)
                sq_sum += float((pred_va_p - y_va_p).square().sum())
            del lu, piv
            err = max(sq_sum, 0.0) / max(n_va_elems, 1)
            if err < best_err:
                best_err = err
                best_alpha = alpha
        val_rel_internal = best_err / va_var
        del g_tr, k_sum_z_tr, k_va_tr

    mean_all, std_all = _scene_mean_std(
        b_train, None, chunk_size=chunk_size, device=device
    )
    g_all, z_mean_all, k_sum_z_all, c_center_all, _ = _dual_gram_and_stats(
        b_train, None, mean_all, std_all, chunk_size=chunk_size, device=device
    )
    g_all.diagonal().add_(best_alpha * max(n_samples, 1))
    lu_all, piv_all = torch.linalg.lu_factor(g_all)
    del g_all

    p_chunk = min(p_dim, max(1024, (64 * 1024 * 1024) // max(n_samples * 8, 1)))
    weight_cpu = torch.empty((d + 1, p_dim), dtype=torch.float64, device="cpu")
    a_all_cpu = torch.empty((n_samples, p_dim), dtype=torch.float64, device="cpu")
    for p0 in range(0, p_dim, p_chunk):
        p1 = min(p0 + p_chunk, p_dim)
        y_all_p = y_clips_f64[c_ids, p0:p1].to(device=device)
        y_sum_p = y_all_p.sum(dim=0, keepdim=True)
        y_tilde_p = y_all_p - c_center_all * (y_sum_p / max(n_samples, 1))
        a_p = torch.linalg.lu_solve(lu_all, piv_all, y_tilde_p)
        b_p = (y_sum_p - k_sum_z_all @ a_p) / (n_samples + _INTERCEPT_EPS)
        weight_cpu[d : d + 1, p0:p1] = b_p.cpu()
        a_all_cpu[:, p0:p1] = a_p.cpu()
    del lu_all, piv_all, k_sum_z_all, y_clips_f64

    d_chunk = min(d, max(1024, (64 * 1024 * 1024) // max(n_samples * 8, 1)))
    for d0 in range(0, d, d_chunk):
        d1 = min(d0 + d_chunk, d)
        b_col = b_train[:, d0:d1].detach().to(device=device, dtype=torch.float64)
        z_col = (b_col - mean_all[:, d0:d1]) / std_all[:, d0:d1]
        z_tilde_col = z_col - c_center_all * z_mean_all[:, d0:d1]
        for p0 in range(0, p_dim, p_chunk):
            p1 = min(p0 + p_chunk, p_dim)
            a_p = a_all_cpu[:, p0:p1].to(device=device)
            weight_cpu[d0:d1, p0:p1] = (z_tilde_col.T @ a_p).cpu()

    return SceneRidge(
        mean=mean_all.cpu(),
        std=std_all.cpu(),
        weight=weight_cpu,
        alpha=best_alpha,
        out_shape=(3, out_size, out_size),
        val_rel_internal=val_rel_internal,
    )


def fit_scene_ridge(
    b_train: Tensor,
    frames_train_u8: Tensor,
    *,
    alphas: Sequence[float] = _SCENE_RIDGES,
    val_frac: float = 0.1,
    clip_ids: Tensor | None = None,
    out_size: int = OUT_SIZE[0],
    split_seed: int = EVAL_SEED + 30,
    chunk_size: int = 256,
    device: torch.device | str | None = None,
) -> SceneRidge:
    """Fit closed-form float64 linear Ridge mapping ``b_train`` ``(N, D)`` ->
    squash-resized ``frames_train_u8`` ``(N_clips, 3, H, W)``.

    Accumulates sufficient statistics and solves linear systems in ``float64`` on
    ``device`` (defaulting to ``b_train.device``) and returns CPU tensors inside
    ``SceneRidge``. Automatically switches to the algebraically equivalent Dual
    solver when ``D > n_tr_rows`` to avoid allocating ``(D+1, D+1)`` matrices.
    Selects ``alpha`` via sufficient-statistics validation on the leak-free
    internal clip validation split, then refits on all training clips.
    """
    if b_train.ndim != 2:
        raise ValueError(f"b_train must be 2-D (N, D), got {tuple(b_train.shape)}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    alpha_list = list(alphas)
    if not alpha_list:
        raise ValueError("alphas must contain at least one penalty value")

    target_device = b_train.device if device is None else torch.device(device)
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    n_samples, d = b_train.shape
    n_clips = int(frames_train_u8.shape[0])
    c_ids = _resolve_clip_ids(n_samples, n_clips, clip_ids)
    tr_clips, va_clips = _split_clip_ids(n_clips, val_frac=val_frac, seed=split_seed)
    is_tr = torch.zeros(n_clips, dtype=torch.bool)
    is_tr[tr_clips] = True
    tr_mask = is_tr[c_ids]
    va_mask = ~tr_mask
    if not bool(tr_mask.any()):
        tr_mask = torch.ones(n_samples, dtype=torch.bool)
        va_mask = ~tr_mask
        va_clips = None

    has_cv = va_clips is not None and bool(va_mask.any()) and len(alpha_list) > 1
    n_tr_rows = int(tr_mask.sum()) if has_cv else n_samples
    if d > n_tr_rows:
        return _fit_scene_ridge_dual(
            b_train,
            frames_train_u8,
            c_ids,
            tr_mask,
            va_mask,
            va_clips,
            alphas=alpha_list,
            out_size=out_size,
            chunk_size=chunk_size,
            device=target_device,
        )

    d1 = d + 1
    eye = torch.eye(d1, dtype=torch.float64, device=target_device)
    eye[-1, -1] = 0.0  # unpenalized intercept
    best_alpha = alpha_list[0]
    val_rel_internal: float | None = None

    if has_cv and va_clips is not None:
        tr_idx = torch.nonzero(tr_mask, as_tuple=False).squeeze(1)
        va_idx = torch.nonzero(va_mask, as_tuple=False).squeeze(1)
        mean_tr, std_tr = _scene_mean_std(
            b_train, tr_idx, chunk_size=chunk_size, device=target_device
        )
        xtx_tr, xty_tr = _accumulate_scene_ridge(
            b_train,
            tr_idx,
            frames_train_u8,
            c_ids[tr_idx],
            mean_tr,
            std_tr,
            out_size=out_size,
            chunk_size=chunk_size,
            device=target_device,
        )
        c_va = c_ids[va_idx]
        xtx_va, xty_va = _accumulate_scene_ridge(
            b_train,
            va_idx,
            frames_train_u8,
            c_va,
            mean_tr,
            std_tr,
            out_size=out_size,
            chunk_size=chunk_size,
            device=target_device,
        )
        va_var, y_va_sq_sum, n_va_elems = _chunked_frame_var(
            frames_train_u8,
            c_va,
            out_size=out_size,
            chunk_size=chunk_size,
            device=target_device,
            per_pixel_mean=len(va_clips) >= 2,
        )
        best_err = math.inf
        for alpha in alpha_list:
            reg = (alpha * max(n_tr_rows, 1)) * eye
            reg[-1, -1] = _INTERCEPT_EPS
            w = torch.linalg.solve(xtx_tr + reg, xty_tr)
            # ||X_va W - Y_va||_F^2 = tr(W^T (X_va^T X_va W - 2 X_va^T Y_va)) + ||Y_va||_F^2
            res = xtx_va @ w
            res.sub_(xty_va, alpha=2.0)
            res.mul_(w)
            sq_sum = float(res.sum()) + y_va_sq_sum
            del res, w
            err = max(sq_sum, 0.0) / max(n_va_elems, 1)
            if err < best_err:
                best_err = err
                best_alpha = alpha
        val_rel_internal = best_err / va_var

        # Reuse disjoint (tr, va) Gram matrices by affine re-standardization M.
        mean_all, std_all = _scene_mean_std(
            b_train, None, chunk_size=chunk_size, device=target_device
        )
        a_scale = (std_tr / std_all).squeeze(0)
        b_shift = ((mean_tr - mean_all) / std_all).squeeze(0)
        xtx_sum = xtx_tr + xtx_va
        del xtx_tr, xtx_va
        m = torch.zeros((d1, d1), dtype=torch.float64, device=target_device)
        m[:d, :d].diagonal().copy_(a_scale)
        m[d, :d] = b_shift
        m[d, d] = 1.0
        xtx_all = m.T @ xtx_sum @ m
        del xtx_sum, m

        xty_tr.add_(xty_va)
        del xty_va
        xty_tr[:d].mul_(a_scale[:, None])
        xty_tr[:d].add_(b_shift[:, None] * xty_tr[d : d + 1])
        xty_all = xty_tr
    else:
        mean_all, std_all = _scene_mean_std(
            b_train, None, chunk_size=chunk_size, device=target_device
        )
        xtx_all, xty_all = _accumulate_scene_ridge(
            b_train,
            None,
            frames_train_u8,
            c_ids,
            mean_all,
            std_all,
            out_size=out_size,
            chunk_size=chunk_size,
            device=target_device,
        )

    reg_all = (best_alpha * max(n_samples, 1)) * eye
    reg_all[-1, -1] = _INTERCEPT_EPS
    weight = torch.linalg.solve(xtx_all + reg_all, xty_all)
    return SceneRidge(
        mean=mean_all.cpu(),
        std=std_all.cpu(),
        weight=weight.cpu(),
        alpha=best_alpha,
        out_shape=(3, out_size, out_size),
        val_rel_internal=val_rel_internal,
    )


def _eval_scene_ridge(
    ridge: SceneRidge,
    b_eval: Tensor,
    frames_eval_u8: Tensor,
    *,
    out_size: int = OUT_SIZE[0],
) -> tuple[float, float, Tensor, Tensor]:
    pred = ridge.predict(b_eval).clamp(0.0, 1.0).cpu()
    tgt = _squash_frames(frames_eval_u8, size=out_size).cpu()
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
    if conf.data.source == "div2k":
        data_root = (
            div2k_data_root(conf.data.div2k.data_version) if root is None else root
        )
        tr_sources = [open_video_source(data_root, conf.data.div2k.train_split)]
        ev_source = open_video_source(data_root, conf.data.div2k.valid_split)
        return tr_sources, ev_source
    if conf.data.source == "lsdir":
        data_root = (
            lsdir_data_root(conf.data.lsdir.data_version) if root is None else root
        )
        tr_sources = [open_video_source(data_root, conf.data.lsdir.train_split)]
        ev_source = open_video_source(data_root, conf.data.lsdir.valid_split)
        return tr_sources, ev_source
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
    depths: Sequence[int] | None = None,
    max_glimpses: int = 2048,
    clip_batch: int = 16,
) -> dict[str, Tensor]:
    """Roll out ``policy`` on ``n_clips`` clips from ``sources`` and collect
    multi-probe frozen ``(ActionPredictor -> y_q)``, ``(b_t, squash_frame_t)``,
    and capped ``(e_ctx, o_ctx)`` glimpses without retaining full 480p/720p clips."""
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
    d_list = (
        sorted({int(d) for d in depths if 1 <= int(d) <= clip_len})
        if depths is not None
        else []
    )
    if depths is not None and not d_list:
        d_list = [clip_len]
    t_depth_indices = [d - 1 for d in d_list]

    dev = models.vae.log_sigma.device
    ctx_gen = torch.Generator().manual_seed(seed + 50)
    q_gen = torch.Generator().manual_seed(seed + 100)

    e_pred_list: list[Tensor] = []
    y_own_list: list[Tensor] = []
    y_ref_list: list[Tensor] = []
    b_probe_list: list[Tensor] = []
    frame_probe_list: list[Tensor] = []
    clip_id_probe_list: list[Tensor] = []
    b_depth_list: list[Tensor] = []
    frame_unique_list: list[Tensor] = []
    e_ctx_list: list[Tensor] = []
    o_ctx_list: list[Tensor] = []
    glimpses_kept = 0
    clip_offset = 0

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

            a_ctx = torch.stack(
                [_scan_trajectory(policy, clip_len, ctx_gen) for _ in range(n)], dim=0
            )
            if static_frame:
                o_ctx = _warp_glimpses(
                    raw,
                    a_ctx,
                    out_size=out_size,
                    retention_radius=retention_radius,
                    cutoff_radius=cutoff_radius,
                    device=dev,
                )
                raw_sq_f = _squash_frames(raw.to(dev), size=out_size).cpu()
                raw_sq_u8 = (raw_sq_f * 255.0).round().clamp(0, 255).to(torch.uint8)
                frame_unique_list.append(raw_sq_u8)
                clips_view: Tensor | None = None
            else:
                clips_view = raw.reshape(n, clip_len, *raw.shape[1:])
                o_ctx = _warp_glimpses(
                    clips_view.reshape(n * clip_len, *clips_view.shape[2:]),
                    a_ctx.reshape(n * clip_len, 2),
                    out_size=out_size,
                    retention_radius=retention_radius,
                    cutoff_radius=cutoff_radius,
                    device=dev,
                ).reshape(n, clip_len, 3, out_size, out_size)
                raw_sq_f = torch.empty(0)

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
                    if static_frame:
                        src_t_frames = raw
                    else:
                        assert clips_view is not None
                        src_t_frames = clips_view[:, t]
                    o_q = _warp_glimpses(
                        src_t_frames,
                        a_q,
                        out_size=out_size,
                        retention_radius=retention_radius,
                        cutoff_radius=cutoff_radius,
                        device=dev,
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
                    if not d_list:
                        b_probe_list.append(b_seq[:, t].detach().cpu())
                        frame_probe_list.append(
                            raw_sq_f
                            if static_frame
                            else _squash_frames(src_t_frames, size=out_size).cpu()
                        )
                        clip_id_probe_list.append(
                            torch.arange(clip_offset, clip_offset + n, dtype=torch.long)
                        )

                if d_list:
                    b_depth_list.append(b_seq[:, t_depth_indices].detach().cpu())

            if glimpses_kept < max_glimpses:
                need = max_glimpses - glimpses_kept
                e_flat = e_ctx.flatten(0, 1)[:need].detach().cpu()
                o_flat = o_ctx.flatten(0, 1)[:need].detach().cpu()
                e_ctx_list.append(e_flat)
                o_ctx_list.append(o_flat)
                glimpses_kept += int(e_flat.shape[0])
            clip_offset += n

    out: dict[str, Tensor] = {
        "e_pred_q": torch.cat(e_pred_list, dim=0),
        "y_own_q": torch.cat(y_own_list, dim=0),
        "y_ref_q": torch.cat(y_ref_list, dim=0),
        "e_ctx": torch.cat(e_ctx_list, dim=0),
        "o_ctx": torch.cat(o_ctx_list, dim=0),
    }
    if static_frame:
        frames_unique = torch.cat(frame_unique_list, dim=0)
        out["frames_unique"] = frames_unique
    if d_list:
        b_depths = torch.cat(b_depth_list, dim=0)
        out["b_depths"] = b_depths
        out["depths"] = torch.tensor(d_list, dtype=torch.long)
        out["b_final"] = b_depths[:, -1]
        if static_frame:
            out["frames_final"] = out["frames_unique"].float() / 255.0
            out["clip_ids_final"] = torch.arange(
                out["frames_unique"].shape[0], dtype=torch.long
            )
    else:
        out["b_final"] = torch.cat(b_probe_list, dim=0)
        out["frames_final"] = torch.cat(frame_probe_list, dim=0)
        out["clip_ids_final"] = torch.cat(clip_id_probe_list, dim=0)
    return out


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


def _representative_indices(n: int, max_shown: int = _MAX_PNG_SHOWN) -> list[int]:
    if n <= max_shown:
        return list(range(n))
    return [round(j * (n - 1) / (max_shown - 1)) for j in range(max_shown)]


def _save_scene_png(path: Path, tgt: Tensor, pred: Tensor) -> None:
    idx = _representative_indices(int(tgt.shape[0]))
    grid = torch.stack([tgt[idx].cpu(), pred[idx].cpu()], dim=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, tile(grid))


def _save_scene_ctx_png(
    path: Path, tgt: Tensor, preds_by_depth: Sequence[Tensor]
) -> None:
    idx = _representative_indices(int(tgt.shape[0]))
    rows = [tgt[idx].cpu(), *(p[idx].cpu() for p in preds_by_depth)]
    grid = torch.stack(rows, dim=0)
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
    posthoc_lr: float | None = None,
    run_posthoc: bool = True,
    eval_scales: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Run Layer 1/2a/3-axis eval + optional Layer 2b posthoc probes on one checkpoint."""
    z_eval = ZurichEvalSet.from_conf(conf, eval_source)
    row = z_eval.evaluate(
        models,
        policy=conf.data.policy,
        precision=conf.model.precision,
    )
    if not run_posthoc:
        if eval_scales is not None:
            for r_val, R_val in eval_scales:
                tag = f"r{int(r_val)}_R{int(R_val)}"
                if (
                    float(r_val) == conf.data.retention_radius
                    and float(R_val) == conf.data.cutoff_radius
                ):
                    row[f"val_rel_{tag}"] = row["val_rel"]
                    if "pa_val_rel" in row:
                        row[f"pa_val_rel_{tag}"] = row["pa_val_rel"]
                    continue
                conf_s = dataclasses.replace(
                    conf,
                    data=dataclasses.replace(
                        conf.data,
                        retention_radius=float(r_val),
                        cutoff_radius=float(R_val),
                    ),
                )
                row_s = ZurichEvalSet.from_conf(conf_s, eval_source).evaluate(
                    models,
                    policy=conf.data.policy,
                    precision=conf.model.precision,
                )
                row[f"val_rel_{tag}"] = row_s["val_rel"]
                if "pa_val_rel" in row_s:
                    row[f"pa_val_rel_{tag}"] = row_s["pa_val_rel"]
        return row

    steps = conf.measure.posthoc_steps if posthoc_steps is None else posthoc_steps
    batch = conf.measure.posthoc_batch if posthoc_batch is None else posthoc_batch
    lr = conf.measure.posthoc_lr if posthoc_lr is None else posthoc_lr
    is_s1 = z_eval.stage == "s1"
    clip_len = (
        min(conf.data.static_steps, conf.measure.eval_clip_len)
        if is_s1
        else conf.measure.eval_clip_len
    )
    clip_len = max(2, clip_len)
    read_len = 1 if is_s1 else clip_len
    n_tr = min(
        conf.measure.posthoc_train_clips,
        sum(len(s) // read_len for s in train_sources),
    )
    n_ev = min(conf.measure.posthoc_eval_clips, len(eval_source) // read_len)
    if n_tr < 1 or n_ev < 1:
        return row

    depths = (
        [d for d in conf.measure.eval_depths if 1 <= d <= clip_len] if is_s1 else None
    )
    if is_s1 and not depths:
        depths = [clip_len]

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
        depths=depths,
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
        depths=depths,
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
        lr=lr,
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

    # 3. SceneDecoder & SceneRidge (b_t -> squash-resized full frame)
    if is_s1 and "b_depths" in tr_data:
        d_list = [int(d) for d in ev_data["depths"].tolist()]
        n_d = len(d_list)
        frames_tr_unique = tr_data["frames_unique"]
        frames_ev_unique = ev_data["frames_unique"]
        n_tr_clips = int(frames_tr_unique.shape[0])
        b_tr_all = tr_data["b_depths"].reshape(n_tr_clips * n_d, -1)
        c_tr_all = torch.arange(n_tr_clips, dtype=torch.long).repeat_interleave(n_d)

        s_dec = fit_scene_decoder(
            b_tr_all.to(dev),
            frames_tr_unique,
            steps=steps,
            batch=batch,
            lr=lr,
            weight_decay=conf.measure.posthoc_weight_decay,
            val_frac=conf.measure.posthoc_val_frac,
            clip_ids=c_tr_all,
            out_size=conf.data.out_size,
            seed=conf.seed + 4,
        )
        s_ridge = fit_scene_ridge(
            b_tr_all,
            frames_tr_unique,
            val_frac=conf.measure.posthoc_val_frac,
            clip_ids=c_tr_all,
            out_size=conf.data.out_size,
            device=dev,
        )

        ctx_preds: list[Tensor] = []
        s_mse, s_rel = 0.0, 0.0
        sl_mse, sl_rel = 0.0, 0.0
        s_tgt = torch.empty(0)
        s_pred = torch.empty(0)
        sl_tgt = torch.empty(0)
        sl_pred = torch.empty(0)
        for idx_d, d in enumerate(d_list):
            b_ev_d = ev_data["b_depths"][:, idx_d]
            s_mse, s_rel, s_tgt, s_pred = _eval_scene_decoder(
                s_dec,
                b_ev_d.to(dev),
                frames_ev_unique,
                out_size=conf.data.out_size,
            )
            sl_mse, sl_rel, sl_tgt, sl_pred = _eval_scene_ridge(
                s_ridge,
                b_ev_d,
                frames_ev_unique,
                out_size=conf.data.out_size,
            )
            row[f"scene_val_rel_t{d}"] = s_rel
            row[f"scene_lin_val_rel_t{d}"] = sl_rel
            ctx_preds.append(s_pred)

        row["scene_mse"] = s_mse
        row["scene_val_rel"] = s_rel
        if s_dec.val_rel_internal is not None:
            row["scene_val_rel_internal"] = s_dec.val_rel_internal
        row["scene_lin_mse"] = sl_mse
        row["scene_lin_val_rel"] = sl_rel
        row["scene_lin_alpha"] = float(s_ridge.alpha)
        _save_scene_png(out_dir / "scene_recon.png", s_tgt, s_pred)
        _save_scene_png(out_dir / "scene_lin_recon.png", sl_tgt, sl_pred)
        _save_scene_ctx_png(out_dir / "scene_ctx_recon.png", s_tgt, ctx_preds)
    else:
        s_dec = fit_scene_decoder(
            tr_data["b_final"].to(dev),
            tr_data["frames_final"],
            steps=steps,
            batch=batch,
            lr=lr,
            weight_decay=conf.measure.posthoc_weight_decay,
            val_frac=conf.measure.posthoc_val_frac,
            clip_ids=tr_data["clip_ids_final"],
            out_size=conf.data.out_size,
            seed=conf.seed + 4,
        )
        s_ridge = fit_scene_ridge(
            tr_data["b_final"],
            tr_data["frames_final"],
            val_frac=conf.measure.posthoc_val_frac,
            clip_ids=tr_data["clip_ids_final"],
            out_size=conf.data.out_size,
            device=dev,
        )
        s_mse, s_rel, s_tgt, s_pred = _eval_scene_decoder(
            s_dec,
            ev_data["b_final"].to(dev),
            ev_data["frames_final"],
            out_size=conf.data.out_size,
        )
        sl_mse, sl_rel, sl_tgt, sl_pred = _eval_scene_ridge(
            s_ridge,
            ev_data["b_final"],
            ev_data["frames_final"],
            out_size=conf.data.out_size,
        )
        row["scene_mse"] = s_mse
        row["scene_val_rel"] = s_rel
        if s_dec.val_rel_internal is not None:
            row["scene_val_rel_internal"] = s_dec.val_rel_internal
        row["scene_lin_mse"] = sl_mse
        row["scene_lin_val_rel"] = sl_rel
        row["scene_lin_alpha"] = float(s_ridge.alpha)
        _save_scene_png(out_dir / "scene_recon.png", s_tgt, s_pred)
        _save_scene_png(out_dir / "scene_lin_recon.png", sl_tgt, sl_pred)

    if eval_scales is not None:
        for r_val, R_val in eval_scales:
            tag = f"r{int(r_val)}_R{int(R_val)}"
            if (
                float(r_val) == conf.data.retention_radius
                and float(R_val) == conf.data.cutoff_radius
            ):
                row[f"val_rel_{tag}"] = row["val_rel"]
                row[f"fixed_val_rel_{tag}"] = row["fixed_val_rel"]
                row[f"scene_val_rel_{tag}"] = row["scene_val_rel"]
                row[f"scene_lin_val_rel_{tag}"] = row["scene_lin_val_rel"]
                if "pa_val_rel" in row:
                    row[f"pa_val_rel_{tag}"] = row["pa_val_rel"]
                continue

            conf_s = dataclasses.replace(
                conf,
                data=dataclasses.replace(
                    conf.data,
                    retention_radius=float(r_val),
                    cutoff_radius=float(R_val),
                ),
            )
            row_s = ZurichEvalSet.from_conf(conf_s, eval_source).evaluate(
                models,
                policy=conf.data.policy,
                precision=conf.model.precision,
            )
            row[f"val_rel_{tag}"] = row_s["val_rel"]
            if "pa_val_rel" in row_s:
                row[f"pa_val_rel_{tag}"] = row_s["pa_val_rel"]

            ev_data_s = _collect_posthoc_samples(
                models,
                [eval_source],
                policy=conf.data.policy,
                precision=conf.model.precision,
                n_clips=n_ev,
                clip_len=clip_len,
                static_frame=is_s1,
                out_size=conf.data.out_size,
                retention_radius=float(r_val),
                cutoff_radius=float(R_val),
                seed=EVAL_SEED + 20,
                ref_vae=None,
                depths=depths,
            )
            pred_own_s = apply_tokenwise_ridge(ridge_own, ev_data_s["e_pred_q"])
            tgt_own_s = ev_data_s["y_own_q"]
            var_own_s = float(
                (tgt_own_s - tgt_own_s.mean(dim=0, keepdim=True))
                .square()
                .mean()
                .clamp(min=1e-12)
            )
            row[f"fixed_val_rel_{tag}"] = (
                float((pred_own_s - tgt_own_s).square().mean()) / var_own_s
            )
            if is_s1 and "b_depths" in ev_data_s:
                b_ev_s = ev_data_s["b_depths"][:, -1]
                frames_ev_s = ev_data_s["frames_unique"]
            else:
                b_ev_s = ev_data_s["b_final"]
                frames_ev_s = ev_data_s["frames_final"]
            _, s_rel_s, _, _ = _eval_scene_decoder(
                s_dec, b_ev_s.to(dev), frames_ev_s, out_size=conf.data.out_size
            )
            _, sl_rel_s, _, _ = _eval_scene_ridge(
                s_ridge, b_ev_s, frames_ev_s, out_size=conf.data.out_size
            )
            row[f"scene_val_rel_{tag}"] = s_rel_s
            row[f"scene_lin_val_rel_{tag}"] = sl_rel_s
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


def _resolve_ckpt_path(run_dir: Path, ckpt_arg: Path) -> Path:
    """Resolve ``ckpt_arg`` as an explicit path, filename under ``run_dir/ckpt``, or stem."""
    if ckpt_arg.is_file():
        return ckpt_arg
    in_ckpt = run_dir / "ckpt" / ckpt_arg
    if in_ckpt.is_file():
        return in_ckpt
    if ckpt_arg.suffix != ".pt":
        with_ext = run_dir / "ckpt" / f"{ckpt_arg}.pt"
        if with_ext.is_file():
            return with_ext
    raise FileNotFoundError(f"checkpoint not found: {ckpt_arg}")


def _override_splits(
    conf: SaccadeConf,
    *,
    train_split: str | None = None,
    valid_split: str | None = None,
) -> SaccadeConf:
    """Override dataset train/valid splits on ``conf`` before opening sources."""
    if train_split is None and valid_split is None:
        return conf
    if conf.data.source == "lsdir":
        lsdir = conf.data.lsdir
        if train_split is not None:
            lsdir = dataclasses.replace(lsdir, train_split=train_split)
        if valid_split is not None:
            lsdir = dataclasses.replace(lsdir, valid_split=valid_split)
        return dataclasses.replace(
            conf, data=dataclasses.replace(conf.data, lsdir=lsdir)
        )
    if conf.data.source == "div2k":
        div2k = conf.data.div2k
        if train_split is not None:
            div2k = dataclasses.replace(div2k, train_split=train_split)
        if valid_split is not None:
            div2k = dataclasses.replace(div2k, valid_split=valid_split)
        return dataclasses.replace(
            conf, data=dataclasses.replace(conf.data, div2k=div2k)
        )
    return conf


def _parse_eval_scales(spec: str) -> tuple[tuple[float, float], ...]:
    """Parse ``r:R,r:R,...`` multiscale specification into ``((r, R), ...)``."""
    pairs: list[tuple[float, float]] = []
    for item in spec.split(","):
        part = item.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"eval scale must have format 'r:R', got {part!r}")
        r_str, big_r_str = part.split(":", 1)
        r_val = float(r_str)
        big_r_val = float(big_r_str)
        if not (0.0 <= r_val < big_r_val < math.inf):
            raise ValueError(
                f"eval scale must satisfy 0 <= r < R < inf, got {(r_val, big_r_val)}"
            )
        pairs.append((r_val, big_r_val))
    if not pairs:
        raise ValueError(
            f"eval_scales must contain at least one 'r:R' pair, got {spec!r}"
        )
    return tuple(pairs)


def posthoc_run(
    run_dir: Path,
    *,
    root: Path | None = None,
    out: Path | None = None,
    ckpt_path: Path | None = None,
    ref_vae_ckpt: Path | None = None,
    device: str | None = None,
    posthoc_steps: int | None = None,
    posthoc_batch: int | None = None,
    posthoc_lr: float | None = None,
    train_split: str | None = None,
    valid_split: str | None = None,
    eval_scales: Sequence[tuple[float, float]] | None = None,
) -> Path:
    """Evaluate checkpoints of ``run_dir`` into ``out`` (default ``run_dir / 'posthoc'``)."""
    cfg_raw = yaml.safe_load((run_dir / "config.yaml").read_text())
    conf = from_dict(cfg_raw)
    if conf.program == "pretrain_vae_pa":
        raise ValueError(
            "posthoc_run only supports program='saccade'; "
            "use evaluate_pretrain_pa for pretrain_vae_pa runs"
        )
    if device is not None:
        conf = dataclasses.replace(conf, device=device)
    conf = _override_splits(conf, train_split=train_split, valid_split=valid_split)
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
        ckpts = [_resolve_ckpt_path(run_dir, ckpt_path)]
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
            posthoc_lr=posthoc_lr,
            run_posthoc=True,
            eval_scales=eval_scales,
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


def _draw_eval_pa_masks(
    n: int,
    *,
    mode: str,
    grid: int,
    gen: torch.Generator,
) -> Tensor:
    """Draw deterministic CPU boolean masks ``(n, grid * grid)`` for PA eval."""
    if mode == "single":
        return draw_spatial_rect_masks(n, grid=grid, gen=gen)
    if mode != "multi_block":
        raise ValueError(
            f"pa_mask_mode must be 'single' or 'multi_block', got {mode!r}"
        )
    return draw_spatial_rect_masks_gpu(
        n,
        grid=grid,
        mode="multi_block",
        device=torch.device("cpu"),
        generator=gen,
    )


def _hemifield_masks(grid: int = PA_GRID) -> dict[str, tuple[Tensor, Tensor, Tensor]]:
    """Return 4 directional spatial hemifield masks ``(hidden_1d, vis_idx, hid_idx)``."""
    rows, cols = torch.meshgrid(
        torch.arange(grid, dtype=torch.long),
        torch.arange(grid, dtype=torch.long),
        indexing="ij",
    )
    half = grid // 2
    specs = {
        "lr_l2r": (cols >= half).reshape(-1),
        "lr_r2l": (cols < half).reshape(-1),
        "tb_t2b": (rows >= half).reshape(-1),
        "tb_b2t": (rows < half).reshape(-1),
    }
    out: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    for name, hidden in specs.items():
        vis_idx = (~hidden).nonzero(as_tuple=False).squeeze(1)
        hid_idx = hidden.nonzero(as_tuple=False).squeeze(1)
        out[name] = (hidden, vis_idx, hid_idx)
    return out


def _fit_eval_matrix_ridge(
    x_train: Tensor,
    y_train: Tensor,
    x_eval: Tensor,
    y_eval: Tensor,
    *,
    alphas: Sequence[float] = _SCENE_RIDGES,
    val_frac: float = 0.2,
    split_seed: int = EVAL_SEED + 73,
    device: torch.device,
) -> float:
    """Closed-form float64 Ridge CV from ``x`` ``(N, D)`` to ``y`` ``(N, P)``,
    automatically using the Dual solver when ``D > n_tr`` and returning
    evaluation relative MSE ``mse / var(y_eval)``."""
    n_fit, d = x_train.shape
    x_tr_all = x_train.detach().to(device=device, dtype=torch.float64)
    y_tr_all = y_train.detach().to(device=device, dtype=torch.float64)
    x_ev = x_eval.detach().to(device=device, dtype=torch.float64)
    y_ev = y_eval.detach().to(device=device, dtype=torch.float64)

    if n_fit >= 10 and len(alphas) > 1:
        tr_idx, va_idx = _split_clip_ids(n_fit, val_frac=val_frac, seed=split_seed)
    elif n_fit >= 5 and len(alphas) > 1:
        cut = max(1, (n_fit * 4) // 5)
        perm = torch.randperm(
            n_fit, generator=torch.Generator().manual_seed(split_seed)
        )
        tr_idx, va_idx = perm[:cut], perm[cut:]
    else:
        tr_idx, va_idx = torch.arange(n_fit, dtype=torch.long), None

    def _fit_solve(
        xf: Tensor,
        yf: Tensor,
        alpha_list: Sequence[float],
        x_val: Tensor | None,
        y_val: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, float]:
        n_rows = int(xf.shape[0])
        mean = xf.mean(dim=0, keepdim=True)
        std = xf.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-8)
        zf = (xf - mean) / std

        if d > n_rows:
            p0 = _INTERCEPT_EPS / (max(n_rows, 1) + _INTERCEPT_EPS)
            c_center = 1.0 - math.sqrt(p0)
            z_sum = zf.sum(dim=0, keepdim=True)
            y_sum = yf.sum(dim=0, keepdim=True)
            z_tilde = zf - c_center * (z_sum / max(n_rows, 1))
            y_tilde = yf - c_center * (y_sum / max(n_rows, 1))
            g = z_tilde @ z_tilde.T
            if x_val is not None and y_val is not None and len(alpha_list) > 1:
                z_val = (x_val - mean) / std
                k_val = z_val @ z_tilde.T
                k_sum_z = z_sum @ z_tilde.T
                best_alpha = alpha_list[0]
                best_err = math.inf
                for alpha in alpha_list:
                    m = g.clone()
                    m.diagonal().add_(alpha * max(n_rows, 1))
                    a_d = torch.linalg.solve(m, y_tilde)
                    b_d = (y_sum - k_sum_z @ a_d) / (n_rows + _INTERCEPT_EPS)
                    err = float((k_val @ a_d + b_d - y_val).square().mean())
                    if err < best_err:
                        best_err = err
                        best_alpha = alpha
                return mean, std, torch.empty(0), torch.empty(0), best_alpha
            alpha0 = alpha_list[0]
            g_reg = g.clone()
            g_reg.diagonal().add_(alpha0 * max(n_rows, 1))
            a_d = torch.linalg.solve(g_reg, y_tilde)
            wz = z_tilde.T @ a_d
            b = (y_sum - z_sum @ wz) / (n_rows + _INTERCEPT_EPS)
            return mean, std, wz, b, alpha0

        ones = torch.ones((n_rows, 1), dtype=torch.float64, device=device)
        aug = torch.cat([zf, ones], dim=-1)
        xtx = aug.T @ aug
        xty = aug.T @ yf
        eye = torch.eye(d + 1, dtype=torch.float64, device=device)
        eye[-1, -1] = 0.0
        if x_val is not None and y_val is not None and len(alpha_list) > 1:
            z_val = (x_val - mean) / std
            aug_val = torch.cat(
                [
                    z_val,
                    torch.ones((z_val.shape[0], 1), dtype=torch.float64, device=device),
                ],
                dim=-1,
            )
            best_alpha = alpha_list[0]
            best_err = math.inf
            for alpha in alpha_list:
                reg = (alpha * max(n_rows, 1)) * eye
                reg[-1, -1] = _INTERCEPT_EPS
                w = torch.linalg.solve(xtx + reg, xty)
                err = float((aug_val @ w - y_val).square().mean())
                if err < best_err:
                    best_err = err
                    best_alpha = alpha
            return mean, std, torch.empty(0), torch.empty(0), best_alpha
        alpha0 = alpha_list[0]
        reg = (alpha0 * max(n_rows, 1)) * eye
        reg[-1, -1] = _INTERCEPT_EPS
        w = torch.linalg.solve(xtx + reg, xty)
        return mean, std, w[:-1], w[-1:], alpha0

    best_alpha = alphas[0]
    if va_idx is not None and len(alphas) > 1:
        tr_dev = tr_idx.to(device)
        va_dev = va_idx.to(device)
        _, _, _, _, best_alpha = _fit_solve(
            x_tr_all[tr_dev],
            y_tr_all[tr_dev],
            alphas,
            x_tr_all[va_dev],
            y_tr_all[va_dev],
        )

    mean, std, wz, b, _ = _fit_solve(x_tr_all, y_tr_all, (best_alpha,), None, None)
    pred = ((x_ev - mean) / std) @ wz + b
    mse = float((pred - y_ev).square().mean())
    tgt_mean = y_ev.mean(dim=0, keepdim=True) if y_ev.shape[0] >= 2 else y_ev.mean()
    var_tgt = float((y_ev - tgt_mean).square().mean().clamp(min=1e-12))
    return mse / var_tgt


def _warp_source_indices(
    source: VideoFrameSource,
    indices: Sequence[int],
    actions: Tensor,
    *,
    out_size: int,
    retention_radius: float,
    cutoff_radius: float,
    device: torch.device,
    batch_size: int = _WARP_BATCH,
) -> Tensor:
    """Read ``source`` at ``indices`` and warp glimpses into CPU uint8 ``(N, 3, S, S)``."""
    chunks: list[Tensor] = []
    n = len(indices)
    for i in range(0, n, batch_size):
        idx_chunk = indices[i : i + batch_size]
        raw = source.read_slice(idx_chunk)
        warped = _warp_glimpses(
            raw,
            actions[i : i + len(idx_chunk)],
            out_size=out_size,
            retention_radius=retention_radius,
            cutoff_radius=cutoff_radius,
            batch_size=batch_size,
            device=device,
        )
        chunks.append(warped.cpu())
    return torch.cat(chunks, dim=0)


def _encode_vae_tokens_chunked(
    vae: PatchVAE,
    obs_u8: Tensor,
    *,
    batch_size: int = 128,
) -> Tensor:
    """Encode ``obs_u8`` ``(N, 3, S, S)`` into CPU ``(N, 64, 4*C)`` VAE tokens."""
    dev = vae.log_sigma.device
    chunks: list[Tensor] = []
    for chunk in obs_u8.split(batch_size):
        mu, _ = vae.posterior(chunk.to(dev))
        chunks.append(merge(mu).detach().float().cpu())
    return torch.cat(chunks, dim=0)


def _encode_visible_hemifield(
    encoder: PAEncoder,
    y_tokens: Tensor,
    hidden_1d: Tensor,
    vis_idx: Tensor,
    *,
    precision: str,
    batch_size: int = 128,
) -> Tensor:
    """Encode ``y_tokens`` with ``hidden_1d`` masked and return flattened visible
    half representations ``(N, 32 * width)`` on CPU."""
    dev = next(encoder.parameters()).device
    h_mask_dev = hidden_1d.to(dev)
    vis_dev = vis_idx.to(dev)
    ctx = (
        torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
        if precision == "bf16"
        else nullcontext()
    )
    chunks: list[Tensor] = []
    for chunk in y_tokens.split(batch_size):
        x = chunk.to(dev)
        hb = h_mask_dev.unsqueeze(0).expand(x.shape[0], -1)
        x_vis = torch.where(hb[..., None], 0.0, x)
        with ctx:
            h = encoder(x_vis, hb)
        chunks.append(h[:, vis_dev].flatten(1).detach().float().cpu())
    return torch.cat(chunks, dim=0)


def _save_pretrain_multiscale_png(
    path: Path,
    vae: PatchVAE,
    scale_obs: Sequence[Tensor],
) -> None:
    """Save multiscale glimpse reconstruction grid ``(2 * n_scales rows, <=8 cols)``."""
    if not scale_obs:
        return
    dev = vae.log_sigma.device
    shown = min(_MAX_PNG_SHOWN, int(scale_obs[0].shape[0]))
    rows: list[Tensor] = []
    for obs_u8 in scale_obs:
        o_s = obs_u8[:shown].to(dev)
        true_f = (o_s.float() / 255.0).cpu()
        vae_rec = vae.decode(vae.posterior(o_s)[0]).clamp(0.0, 1.0).cpu()
        rows.extend([true_f, vae_rec])
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, tile(torch.stack(rows, dim=0)))


def _save_pretrain_hemifield_png(
    path: Path,
    vae: PatchVAE,
    pa_encoder: PAEncoder,
    pa_predictor: PAPredictor,
    obs_u8: Tensor,
    y_tokens: Tensor,
    hidden_1d: Tensor,
    *,
    precision: str,
) -> None:
    """Save 4-row hemifield completion grid: true, vae, masked input, PA completion."""
    dev = vae.log_sigma.device
    shown = min(_MAX_PNG_SHOWN, int(obs_u8.shape[0]))
    o_s = obs_u8[:shown].to(dev)
    y_s = y_tokens[:shown].to(dev)
    hb = hidden_1d.to(dev).unsqueeze(0).expand(shown, -1)
    y_vis = torch.where(hb[..., None], 0.0, y_s)
    terms = pa_terms(pa_encoder, pa_predictor, y_s, hb, precision=precision)
    y_comp = torch.where(hb[..., None], terms["predictions"], y_s)

    latent_grid = o_s.shape[-1] // vae.patch
    true_f = (o_s.float() / 255.0).cpu()
    vae_rec = vae.decode(unmerge(y_s, grid=latent_grid)).clamp(0.0, 1.0).cpu()
    vis_rec = vae.decode(unmerge(y_vis, grid=latent_grid)).clamp(0.0, 1.0).cpu()
    comp_rec = vae.decode(unmerge(y_comp, grid=latent_grid)).clamp(0.0, 1.0).cpu()
    grid = torch.stack([true_f, vae_rec, vis_rec, comp_rec], dim=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, tile(grid))


@torch.no_grad()
def evaluate_pretrain_pa(
    conf: SaccadeConf,
    *,
    vae: PatchVAE,
    pa_encoder: PAEncoder,
    pa_predictor: PAPredictor,
    eval_source: VideoFrameSource,
    n_eval_images: int = 128,
    n_fit_images: int = 512,
    pa_mask_mode: str = "single",
    scales: Sequence[tuple[float, float]] = (
        (64.0, 200.0),
        (32.0, 720.0),
        (12.0, 1200.0),
    ),
    out_dir: Path | None = None,
) -> dict[str, float]:
    """Evaluate pretrained ``PatchVAE + PA`` on ``eval_source`` (e.g. ``div2k_train``).

    Samples strictly disjoint internal fit and eval images deterministically with
    seed ``EVAL_SEED + 70`` and computes:
    - Standard ``(32.0, 720.0)`` metrics (``pa_val_rel``, ``vae_val_rel``, ``pa_rank``)
    - Multiscale ``(r, R)`` grid metrics (``vae_val_rel_r...``, ``pa_val_rel_r...``, ``pa_rank_r...``)
    - 4-direction spatial hemifield completion (``left<->right``, ``top<->bottom``)
      comparing trained ``PA`` against ``VAE@t`` and step-0 ``init-h@vae`` controls.
    """
    if n_eval_images < 1 or n_fit_images < 1:
        raise ValueError(
            f"n_eval_images and n_fit_images must be >= 1, got {n_eval_images}, {n_fit_images}"
        )
    if pa_mask_mode not in ("single", "multi_block"):
        raise ValueError(
            f"pa_mask_mode must be 'single' or 'multi_block', got {pa_mask_mode!r}"
        )
    total = len(eval_source)
    if total < 2:
        raise ValueError(f"eval_source must have >= 2 images, got {total}")

    if total >= n_fit_images + n_eval_images:
        n_fit = n_fit_images
        n_eval = n_eval_images
    else:
        n_eval = max(1, min(n_eval_images, total // 5 or 1))
        n_fit = max(1, min(n_fit_images, total - n_eval))

    split_gen = torch.Generator().manual_seed(EVAL_SEED + 70)
    perm = torch.randperm(total, generator=split_gen)
    fit_indices = perm[:n_fit].tolist()
    eval_indices = perm[n_fit : n_fit + n_eval].tolist()

    act_gen = torch.Generator().manual_seed(EVAL_SEED + 71)
    a_fit = torch.rand((n_fit, 2), generator=act_gen, dtype=torch.float32) * 2.0 - 1.0
    a_eval = torch.rand((n_eval, 2), generator=act_gen, dtype=torch.float32) * 2.0 - 1.0
    mask_gen = torch.Generator().manual_seed(EVAL_SEED + 72)
    pa_masks = _draw_eval_pa_masks(
        n_eval, mode=pa_mask_mode, grid=PA_GRID, gen=mask_gen
    )

    dev = vae.log_sigma.device
    out_size = conf.data.out_size
    precision = conf.model.precision

    def _eval_at_scale(
        r_val: float, R_val: float
    ) -> tuple[Tensor, Tensor, dict[str, float]]:
        obs_u8 = _warp_source_indices(
            eval_source,
            eval_indices,
            a_eval,
            out_size=out_size,
            retention_radius=r_val,
            cutoff_radius=R_val,
            device=dev,
        )
        vae_stats = _vae_sanity(vae, obs_u8)
        # Compute pixel variance on eval glimpses for relative VAE MSE.
        sq_mean = 0.0
        n_pix = 0
        sum_pix = torch.zeros((1, 3, out_size, out_size), dtype=torch.float64)
        for chunk in obs_u8.split(128):
            xf = chunk.double() / 255.0
            sum_pix += xf.sum(dim=0, keepdim=True)
        ref_mean = (
            sum_pix / max(n_eval, 1) if n_eval >= 2 else sum_pix.mean() / max(n_eval, 1)
        )
        for chunk in obs_u8.split(128):
            xf = chunk.double() / 255.0
            sq_mean += float((xf - ref_mean).square().sum())
            n_pix += xf.numel()
        var_img = max(sq_mean / max(n_pix, 1), 1e-12)
        vae_val_rel = vae_stats["vae_mse"] / var_img

        y_tokens = _encode_vae_tokens_chunked(vae, obs_u8)
        y_dev = y_tokens.to(dev)
        e_chunks: list[Tensor] = []
        for chunk in y_dev.split(128):
            e_chunks.append(encode_full(pa_encoder, chunk, precision=precision))
        e_full = torch.cat(e_chunks, dim=0)

        m_dev = pa_masks.to(dev)
        loss_sum = 0.0
        for y_c, m_c in zip(y_dev.split(128), m_dev.split(128), strict=True):
            terms = pa_terms(pa_encoder, pa_predictor, y_c, m_c, precision=precision)
            loss_sum += float(terms["loss"].detach()) * y_c.shape[0]
        pa_mse = loss_sum / max(n_eval, 1)
        y_mean = y_dev.mean(dim=(0, 1), keepdim=True) if n_eval >= 2 else y_dev.mean()
        var_y = float((y_dev - y_mean).square().mean().clamp(min=1e-12))
        pa_val_rel = pa_mse / var_y
        pa_rank = _safe_effective_rank(e_full.mean(dim=1))

        return (
            obs_u8,
            y_tokens,
            {
                **vae_stats,
                "vae_val_rel": vae_val_rel,
                "pa_val_rel": pa_val_rel,
                "pa_rank": pa_rank,
            },
        )

    results: dict[str, float] = {}
    scale_cache: dict[tuple[float, float], tuple[Tensor, Tensor, dict[str, float]]] = {}
    scale_obs_list: list[Tensor] = []

    for r_val, R_val in scales:
        key = (float(r_val), float(R_val))
        obs_s, y_s, stats_s = _eval_at_scale(*key)
        scale_cache[key] = (obs_s, y_s, stats_s)
        scale_obs_list.append(obs_s)
        tag = f"r{int(r_val)}_R{int(R_val)}"
        results[f"vae_val_rel_{tag}"] = stats_s["vae_val_rel"]
        results[f"pa_val_rel_{tag}"] = stats_s["pa_val_rel"]
        results[f"pa_rank_{tag}"] = stats_s["pa_rank"]

    std_key = (_PRETRAIN_STD_R, _PRETRAIN_STD_BIG_R)
    if std_key in scale_cache:
        obs_ev_std, y_ev_std, stats_std = scale_cache[std_key]
    else:
        obs_ev_std, y_ev_std, stats_std = _eval_at_scale(*std_key)

    results["pa_val_rel"] = stats_std["pa_val_rel"]
    results["vae_val_rel"] = stats_std["vae_val_rel"]
    results["pa_rank"] = stats_std["pa_rank"]
    results["vae_mse"] = stats_std["vae_mse"]
    results["used"] = stats_std["used"]
    results["log_sigma"] = stats_std["log_sigma"]

    # Spatial hemifield completion (4 directions: left<->right, top<->bottom) at standard (32, 720)
    obs_fit_std = _warp_source_indices(
        eval_source,
        fit_indices,
        a_fit,
        out_size=out_size,
        retention_radius=_PRETRAIN_STD_R,
        cutoff_radius=_PRETRAIN_STD_BIG_R,
        device=dev,
    )
    y_fit_std = _encode_vae_tokens_chunked(vae, obs_fit_std)

    raw_enc = getattr(pa_encoder, "_orig_mod", pa_encoder)
    enc_width = int(getattr(raw_enc, "width", conf.model.pa_width))
    enc_heads = int(getattr(raw_enc, "heads", conf.model.pa_heads))
    enc_depth = int(getattr(raw_enc, "depth", conf.model.pa_depth))
    embed_mod = getattr(raw_enc, "embed", None)
    enc_mask_token = (
        getattr(embed_mod, "mask_token", None) is not None
        if embed_mod is not None
        else conf.model.pa_mask_token
    )
    init_pa_enc, _ = build_pa(
        seed=conf.seed,
        device=str(dev),
        dim_in=int(y_ev_std.shape[-1]),
        grid=PA_GRID,
        width=enc_width,
        heads=enc_heads,
        depth=enc_depth,
        pred_width=conf.model.pa_pred_width,
        pred_heads=conf.model.pa_pred_heads,
        pred_depth=conf.model.pa_pred_depth,
        mask_token=enc_mask_token,
        checkpoint_blocks=False,
        param=conf.model.param,
    )
    init_pa_enc.eval()

    hemi_masks = _hemifield_masks(PA_GRID)
    vae_rels: dict[str, float] = {}
    inith_rels: dict[str, float] = {}
    pa_rels: dict[str, float] = {}
    pred_rels: dict[str, float] = {}

    for dir_name, (hidden_1d, vis_idx, hid_idx) in hemi_masks.items():
        y_tgt_fit = y_fit_std[:, hid_idx].flatten(1)
        y_tgt_ev = y_ev_std[:, hid_idx].flatten(1)

        # 1. VAE@t visible tokens -> opposite-half VAE@t tokens
        x_vae_fit = y_fit_std[:, vis_idx].flatten(1)
        x_vae_ev = y_ev_std[:, vis_idx].flatten(1)
        vae_rels[dir_name] = _fit_eval_matrix_ridge(
            x_vae_fit, y_tgt_fit, x_vae_ev, y_tgt_ev, device=dev
        )

        # 2. init-h@vae (untrained step-0 PAEncoder on VAE@t visible tokens)
        x_init_fit = _encode_visible_hemifield(
            init_pa_enc, y_fit_std, hidden_1d, vis_idx, precision=precision
        )
        x_init_ev = _encode_visible_hemifield(
            init_pa_enc, y_ev_std, hidden_1d, vis_idx, precision=precision
        )
        inith_rels[dir_name] = _fit_eval_matrix_ridge(
            x_init_fit, y_tgt_fit, x_init_ev, y_tgt_ev, device=dev
        )

        # 3. Trained PAEncoder visible tokens -> opposite-half VAE@t tokens
        x_pa_fit = _encode_visible_hemifield(
            pa_encoder, y_fit_std, hidden_1d, vis_idx, precision=precision
        )
        x_pa_ev = _encode_visible_hemifield(
            pa_encoder, y_ev_std, hidden_1d, vis_idx, precision=precision
        )
        pa_rels[dir_name] = _fit_eval_matrix_ridge(
            x_pa_fit, y_tgt_fit, x_pa_ev, y_tgt_ev, device=dev
        )

        # 4. Direct PAPredictor completion on hidden half
        sq_sum = 0.0
        n_elems = 0
        for chunk in y_ev_std.split(128):
            y_c = chunk.to(dev)
            hb = hidden_1d.to(dev).unsqueeze(0).expand(y_c.shape[0], -1)
            terms = pa_terms(pa_encoder, pa_predictor, y_c, hb, precision=precision)
            pred_h = terms["predictions"][:, hid_idx.to(dev)]
            tgt_h = y_c[:, hid_idx.to(dev)]
            sq_sum += float((pred_h - tgt_h).square().double().sum())
            n_elems += tgt_h.numel()
        tgt_ev_mean = (
            y_tgt_ev.mean(dim=0, keepdim=True)
            if y_tgt_ev.shape[0] >= 2
            else y_tgt_ev.mean()
        )
        var_tgt = float(
            (y_tgt_ev - tgt_ev_mean).square().double().mean().clamp(min=1e-12)
        )
        pred_rels[dir_name] = (sq_sum / max(n_elems, 1)) / var_tgt

    results["hemi_vae_lr_rel"] = 0.5 * (vae_rels["lr_l2r"] + vae_rels["lr_r2l"])
    results["hemi_vae_tb_rel"] = 0.5 * (vae_rels["tb_t2b"] + vae_rels["tb_b2t"])
    results["hemi_vae_rel"] = sum(vae_rels.values()) / 4.0

    results["hemi_inith_lr_rel"] = 0.5 * (inith_rels["lr_l2r"] + inith_rels["lr_r2l"])
    results["hemi_inith_tb_rel"] = 0.5 * (inith_rels["tb_t2b"] + inith_rels["tb_b2t"])
    results["hemi_inith_vae_rel"] = sum(inith_rels.values()) / 4.0

    results["hemi_lr_rel"] = 0.5 * (pa_rels["lr_l2r"] + pa_rels["lr_r2l"])
    results["hemi_tb_rel"] = 0.5 * (pa_rels["tb_t2b"] + pa_rels["tb_b2t"])
    results["hemi_pa_rel"] = sum(pa_rels.values()) / 4.0
    results["pa_hemi_pred_rel"] = sum(pred_rels.values()) / 4.0

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        _save_pretrain_multiscale_png(
            out_dir / "pretrain_multiscale.png", vae, scale_obs_list
        )
        _save_pretrain_hemifield_png(
            out_dir / "pretrain_hemifield.png",
            vae,
            pa_encoder,
            pa_predictor,
            obs_ev_std,
            y_ev_std,
            hemi_masks["lr_l2r"][0],
            precision=precision,
        )

    return results


def _sample_static_squashed_frames(
    sources: Sequence[VideoFrameSource],
    n_clips: int,
    *,
    out_size: int,
    seed: int,
    device: torch.device,
    batch_size: int = _WARP_BATCH,
) -> Tensor:
    """Sample up to ``n_clips`` frames across ``sources`` and squash-resize to uint8 ``(N, 3, S, S)``."""
    slots = [len(src) for src in sources]
    total_slots = sum(slots)
    if total_slots < 1:
        raise ValueError("sources must contain at least 1 frame")
    target_clips = min(n_clips, total_slots)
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

    chunks: list[Tensor] = []
    for i, (src, take) in enumerate(zip(sources, takes, strict=True)):
        if take <= 0:
            continue
        starts = eval_clip_starts(len(src), clips=take, length=1, seed=seed + i)
        idx_list = starts.tolist()
        for b0 in range(0, len(idx_list), batch_size):
            raw = src.read_slice(idx_list[b0 : b0 + batch_size])
            sq_f = _squash_frames(raw.to(device), size=out_size)
            chunks.append((sq_f * 255.0).round().clamp(0, 255).to(torch.uint8).cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _extract_oracle_features(
    frames_sq_u8: Tensor,
    *,
    vae: PatchVAE,
    pa_encoder: PAEncoder | None = None,
    world_model: WorldModel | None = None,
    oracle_mode: str = "vae",
    precision: str = "fp32",
    batch_size: int = 128,
) -> Tensor:
    """Extract deterministic full-image oracle features ``(N, D_feat)`` on CPU."""
    if oracle_mode not in ORACLE_MODES:
        raise ValueError(
            f"oracle_mode must be one of {ORACLE_MODES}, got {oracle_mode!r}"
        )
    dev = vae.log_sigma.device
    feats: list[Tensor] = []
    for chunk in frames_sq_u8.split(batch_size):
        mu, _ = vae.posterior(chunk.to(dev))
        if oracle_mode == "vae":
            feat = mu.flatten(1)
        elif oracle_mode == "pa_raw":
            assert pa_encoder is not None
            e_full = encode_full(pa_encoder, merge(mu), precision=precision)
            feat = e_full.flatten(1)
        else:
            assert pa_encoder is not None
            e_full = encode_full(pa_encoder, merge(mu), precision=precision)
            entry_conv = getattr(world_model, "entry_conv", None)
            if isinstance(entry_conv, nn.Conv2d):
                img = e_full.reshape(e_full.shape[0], PA_GRID, PA_GRID, -1).movedim(
                    -1, -3
                )
                feat = entry_conv(img).flatten(1)
            else:
                feat = e_full.flatten(1)
        feats.append(feat.detach().float().cpu())
    return torch.cat(feats, dim=0)


def evaluate_scene_decoder_oracle(
    train_sources: Sequence[VideoFrameSource],
    eval_source: VideoFrameSource,
    conf: SaccadeConf,
    *,
    models: SaccadeModels | None = None,
    oracle_mode: str = "vae",
    device: torch.device | str | None = None,
    posthoc_train_clips: int | None = None,
    posthoc_eval_clips: int | None = None,
    posthoc_steps: int | None = None,
    posthoc_batch: int | None = None,
    lr: float | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 0 full-image ``SceneDecoder`` & ``SceneRidge`` oracle check.

    Extracts deterministic full-image VAE (``mu.flatten(1)``), PA compressed
    (``oracle_mode='pa'``), or raw PA-Full (``oracle_mode='pa_raw'``,
    bypassing ``world_model.entry_conv``) features from squash-resized
    ``128x128`` frames, fits ``SceneDecoder`` and ``SceneRidge`` strictly on the
    internal train/val split of ``train_sources``, and evaluates on held-out
    ``eval_source``.
    """
    if oracle_mode not in ORACLE_MODES:
        raise ValueError(
            f"oracle_mode must be one of {ORACLE_MODES}, got {oracle_mode!r}"
        )
    dev_str = conf.device if device is None else str(device)
    dev = torch.device(dev_str)

    if models is None:
        if oracle_mode == "vae":
            vae = build_vae(
                seed=conf.seed,
                device=dev_str,
                patch=conf.model.vae_patch,
                channels=conf.model.vae_channels,
                width=conf.model.vae_width,
            )
            pa_enc = None
            wm: WorldModel | None = None
        else:
            if not conf.model.use_pa:
                raise ValueError(
                    f"oracle_mode={oracle_mode!r} requires model.use_pa=True"
                )
            built = build_models(conf, device=dev_str)
            vae = built.vae
            pa_enc = built.pa_encoder
            wm = built.world_model if oracle_mode == "pa" else None
    else:
        vae = models.vae.to(dev)
        pa_enc = models.pa_encoder.to(dev) if models.pa_encoder is not None else None
        wm = models.world_model.to(dev)
        if oracle_mode in ("pa", "pa_raw") and pa_enc is None:
            raise ValueError(f"oracle_mode={oracle_mode!r} requires models.pa_encoder")

    n_tr_req = (
        conf.measure.posthoc_train_clips
        if posthoc_train_clips is None
        else posthoc_train_clips
    )
    n_ev_req = (
        conf.measure.posthoc_eval_clips
        if posthoc_eval_clips is None
        else posthoc_eval_clips
    )
    steps = conf.measure.posthoc_steps if posthoc_steps is None else posthoc_steps
    batch = conf.measure.posthoc_batch if posthoc_batch is None else posthoc_batch
    eff_lr = conf.measure.posthoc_lr if lr is None else lr
    out_size = conf.data.out_size

    tr_sq_u8 = _sample_static_squashed_frames(
        train_sources, n_tr_req, out_size=out_size, seed=EVAL_SEED + 10, device=dev
    )
    ev_sq_u8 = _sample_static_squashed_frames(
        [eval_source], n_ev_req, out_size=out_size, seed=EVAL_SEED + 20, device=dev
    )

    feat_tr = _extract_oracle_features(
        tr_sq_u8,
        vae=vae,
        pa_encoder=pa_enc,
        world_model=wm,
        oracle_mode=oracle_mode,
        precision=conf.model.precision,
    )
    feat_ev = _extract_oracle_features(
        ev_sq_u8,
        vae=vae,
        pa_encoder=pa_enc,
        world_model=wm,
        oracle_mode=oracle_mode,
        precision=conf.model.precision,
    )

    s_dec = fit_scene_decoder(
        feat_tr.to(dev),
        tr_sq_u8,
        steps=steps,
        batch=batch,
        lr=eff_lr,
        weight_decay=conf.measure.posthoc_weight_decay,
        val_frac=conf.measure.posthoc_val_frac,
        out_size=out_size,
        seed=conf.seed + 4,
    )
    s_ridge = fit_scene_ridge(
        feat_tr,
        tr_sq_u8,
        val_frac=conf.measure.posthoc_val_frac,
        out_size=out_size,
        device=dev,
    )
    s_mse, s_rel, s_tgt, s_pred = _eval_scene_decoder(
        s_dec, feat_ev.to(dev), ev_sq_u8, out_size=out_size
    )
    sl_mse, sl_rel, sl_tgt, sl_pred = _eval_scene_ridge(
        s_ridge, feat_ev, ev_sq_u8, out_size=out_size
    )

    valid_split = (
        conf.data.lsdir.valid_split
        if conf.data.source == "lsdir"
        else (conf.data.div2k.valid_split if conf.data.source == "div2k" else "valid")
    )
    summary: dict[str, Any] = {
        "oracle_mode": oracle_mode,
        "valid_split": valid_split,
        "oracle_feat_dim": int(feat_tr.shape[1]),
        "oracle_n_train": int(feat_tr.shape[0]),
        "oracle_n_eval": int(ev_sq_u8.shape[0]),
        "oracle_scene_mse": s_mse,
        "oracle_scene_val_rel": s_rel,
        "oracle_scene_lin_mse": sl_mse,
        "oracle_scene_lin_val_rel": sl_rel,
        "oracle_scene_lin_alpha": float(s_ridge.alpha),
        "oracle_scene_val_rel_internal": s_dec.val_rel_internal,
        "oracle_scene_lin_val_rel_internal": s_ridge.val_rel_internal,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        _save_scene_png(out_dir / "oracle_scene_recon.png", s_tgt, s_pred)
        _save_scene_png(out_dir / "oracle_scene_lin_recon.png", sl_tgt, sl_pred)
        write_json(out_dir / "oracle_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point: ``python -m exp.saccade.eval <run_dir> [...]`` or ``--oracle``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        type=Path,
        nargs="?",
        help="Run directory (optional when --oracle is set)",
    )
    parser.add_argument("--root", type=Path, help="Prepared dataset root")
    parser.add_argument(
        "--out", type=Path, help="Output directory (default: run_dir/posthoc)"
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        help="Evaluate a single checkpoint (path, filename, or stem under ckpt/)",
    )
    parser.add_argument(
        "--ref-vae", type=Path, help="Frozen reference Stage-1 VAE ckpt"
    )
    parser.add_argument("--device", type=str, help="Device override (e.g. cpu, cuda)")
    parser.add_argument("--fit-steps", type=int, help="Posthoc decoder training steps")
    parser.add_argument("--steps", type=int, help="Alias for --fit-steps")
    parser.add_argument("--fit-batch", type=int, help="Posthoc decoder batch size")
    parser.add_argument("--fit-lr", type=float, help="Posthoc decoder learning rate")
    parser.add_argument(
        "--oracle",
        action="store_true",
        help="Run Stage 0 full-image SceneDecoder oracle check",
    )
    parser.add_argument(
        "--oracle-mode",
        choices=ORACLE_MODES,
        default="vae",
        help="Oracle feature extractor mode (default: vae)",
    )
    parser.add_argument(
        "--source",
        choices=("lsdir", "div2k", "tours", "synthetic"),
        help="Dataset source override when running --oracle without run_dir",
    )
    parser.add_argument(
        "--split",
        type=str,
        help="Training split override (e.g. train or div2k_train)",
    )
    parser.add_argument(
        "--valid-split",
        type=str,
        help="Validation/eval split override (e.g. div2k_train or valid)",
    )
    parser.add_argument(
        "--eval-scales",
        type=str,
        help="Comma-separated r:R pairs for multiscale downstream eval (e.g. 64:200,32:720,12:1200)",
    )
    parser.add_argument(
        "--train-clips",
        type=int,
        help="Posthoc training clips override for --oracle",
    )
    parser.add_argument(
        "--eval-clips",
        type=int,
        help="Posthoc eval clips override for --oracle",
    )
    args = parser.parse_args(argv)
    steps = args.fit_steps if args.fit_steps is not None else args.steps
    eval_scales = (
        _parse_eval_scales(args.eval_scales) if args.eval_scales is not None else None
    )

    if args.oracle:
        if args.run_dir is not None and (args.run_dir / "config.yaml").is_file():
            cfg_raw = yaml.safe_load((args.run_dir / "config.yaml").read_text())
            conf = from_dict(cfg_raw)
        else:
            source = "lsdir" if args.source is None else args.source
            lsdir_conf = LsdirDataConf(
                train_split=args.split if args.split is not None else "train",
                valid_split=args.valid_split
                if args.valid_split is not None
                else "valid",
            )
            data_conf = DataConf(
                source=source,
                lsdir=lsdir_conf,
                static_steps=32,
                src_width=1280,
                src_height=720,
                out_size=128,
                retention_radius=32.0,
                cutoff_radius=720.0,
            )
            measure_conf = MeasureConf(
                stage="s1",
                duration=307200.0,
                every=307200.0,
                eval_clip_len=32,
                posthoc_lr=1e-3,
                posthoc_train_clips=12000,
                posthoc_eval_clips=100,
                posthoc_steps=12000,
                posthoc_batch=128,
            )
            conf = SaccadeConf(
                name="saccade/oracle",
                device="cpu" if args.device is None else args.device,
                data=data_conf,
                measure=measure_conf,
            )

        if args.device is not None:
            conf = dataclasses.replace(conf, device=args.device)
        conf = _override_splits(
            conf, train_split=args.split, valid_split=args.valid_split
        )

        configure_determinism(conf.device)
        tr_sources, ev_source = _open_sources_for_eval(conf, root=args.root)
        models: SaccadeModels | None = None
        if args.ckpt is not None:
            if args.run_dir is None:
                parser.error("--ckpt with --oracle requires run_dir")
            models = build_models(conf)
            ckpt.load_eval(
                _resolve_ckpt_path(args.run_dir, args.ckpt), models.modules()
            )

        out_dir = (
            args.out
            if args.out is not None
            else (
                args.run_dir / "oracle"
                if args.run_dir is not None
                else Path("outputs/oracle")
            )
        )
        summary = evaluate_scene_decoder_oracle(
            tr_sources,
            ev_source,
            conf,
            models=models,
            oracle_mode=args.oracle_mode,
            device=conf.device,
            posthoc_train_clips=args.train_clips,
            posthoc_eval_clips=args.eval_clips,
            posthoc_steps=steps,
            posthoc_batch=args.fit_batch,
            lr=args.fit_lr,
            out_dir=out_dir,
        )
        print(json.dumps(summary, indent=2))
        return out_dir

    if args.run_dir is None:
        parser.error("run_dir is required unless --oracle is set")
    return posthoc_run(
        args.run_dir,
        root=args.root,
        out=args.out,
        ckpt_path=args.ckpt,
        ref_vae_ckpt=args.ref_vae,
        device=args.device,
        posthoc_steps=steps,
        posthoc_batch=args.fit_batch,
        posthoc_lr=args.fit_lr,
        train_split=args.split,
        valid_split=args.valid_split,
        eval_scales=eval_scales,
    )


if __name__ == "__main__":
    main()
