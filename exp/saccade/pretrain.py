"""Dedicated ``pretrain_vae_pa`` program for ``exp/saccade``.

Trains Stage 1 ``PatchVAE`` and Stage 2 ``PAEncoder`` + ``PAPredictor`` on
single-frame multi-gaze glimpses with optional variable-scale ``(r, R)``
foveation directly on GPU, double-buffered HWC ``uint8`` prefetching,
``channels_last`` VAE convolutions, and ``torch.compile`` support.

Never imports ``torch.optim``, ``torchvision``, or top-level ``torch._dynamo``,
and strictly refuses ``data.lsdir.valid_split == "valid"`` (``DIV2K_valid_HR``
is isolated until Stage P3).
"""

import json
import math
import subprocess
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import torch
from mujou.pc.optim import BoundOptimizer
from torch import Tensor, nn

from exp.lib.elbo import LEVELS, gauss_kl, gauss_nll
from exp.lib.png import write_png
from exp.lib.rundir import atomic_open
from exp.saccade.data import (
    SyntheticVideoSource,
    VideoFrameSource,
    div2k_data_root,
    lsdir_data_root,
    open_video_source,
    tours_data_root,
    train_videos,
)
from exp.saccade.eval import evaluate_pretrain_pa
from exp.saccade.fovea import (
    action_to_focus,
    focus_resize_multi,
    focus_resize_variable,
)
from exp.saccade.optim import make_pretrain_optimizers
from exp.saccade.pa import (
    PA_GRID,
    PAEncoder,
    PAPredictor,
    build_pa,
    draw_spatial_rect_masks_gpu,
)
from exp.saccade.runner import Schedule, every
from exp.saccade.schema import SaccadeConf
from exp.saccade.stream import PretrainBatchPrefetcher
from exp.saccade.vae import PatchVAE, build_vae, merge, picture as vae_picture

__all__ = [
    "PROGRAM",
    "PretrainBuilt",
    "PretrainProgram",
    "load_pretrained_vae_pa",
    "pretrain_schedule_of",
    "save_pretrained_vae_pa",
]

NOISE_SEED = 13
BUNDLE_FORMAT_VERSION = 1
_BUNDLE_STEM = "pretrained_vae_pa"
_REPO_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def _repo_shas() -> tuple[str, str]:
    """Return ``(git_sha, mujou_sha)`` for the current checkout.

    Verifies ``--show-toplevel`` matches the target directory so fleet
    snapshots without ``mujou/.git`` never inherit the parent checkout SHA
    as ``mujou_sha``; falls back to ``CODE.json`` or ``git submodule status``.
    """

    def _head(repo: Path) -> str:
        if not (repo / ".git").exists():
            return "unknown"
        try:
            top = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            if Path(top).resolve() != repo.resolve():
                return "unknown"
            out = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            return out.stdout.strip()
        except OSError, subprocess.CalledProcessError:
            return "unknown"

    git_sha = _head(_REPO_ROOT)
    mujou_sha = _head(_REPO_ROOT / "mujou")

    if mujou_sha == "unknown" and git_sha != "unknown":
        try:
            sub = subprocess.run(
                ["git", "-C", str(_REPO_ROOT), "submodule", "status", "mujou"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            if sub:
                mujou_sha = sub.lstrip("+- ").split()[0]
        except OSError, subprocess.CalledProcessError:
            pass

    if git_sha == "unknown" or mujou_sha == "unknown":
        for cand in (Path.cwd() / "CODE.json", _REPO_ROOT / "CODE.json"):
            if cand.is_file():
                try:
                    code = json.loads(cand.read_text(encoding="utf-8"))
                except OSError, ValueError:
                    continue
                if isinstance(code, dict):
                    if git_sha == "unknown":
                        git_sha = str(
                            code.get("snap") or code.get("base_head") or "unknown"
                        )
                    if mujou_sha == "unknown":
                        mujou_sha = str(code.get("mujou_base") or "unknown")
                    break

    return git_sha, mujou_sha


def _unwrap_module[M: nn.Module](mod: M) -> M:
    """Unwrap ``torch.compile`` ``_orig_mod`` if present."""
    return cast(M, getattr(mod, "_orig_mod", mod))


def _clean_state_dict(mod: nn.Module) -> dict[str, Tensor]:
    """Return CPU contiguous ``state_dict`` stripped of ``_orig_mod.`` prefixes."""
    raw = _unwrap_module(mod)
    return {
        k.replace("_orig_mod.", ""): v.detach().cpu().contiguous()
        for k, v in raw.state_dict().items()
    }


def _strip_orig_mod_keys(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Strip ``_orig_mod.`` prefixes from loaded ``state_dict`` keys."""
    return {k.replace("_orig_mod.", ""): v for k, v in state.items()}


def _autocast_ctx(device: torch.device, amp_bf16: bool) -> Any:
    return (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if amp_bf16
        else nullcontext()
    )


def _prepare_compile_runtime(device: torch.device) -> None:
    """Configure single-process Inductor compilation lazily when ``compile_model=True``."""
    import importlib

    import torch._inductor.config as inductor_cfg

    inductor_cfg.compile_threads = 1
    if device.type == "cuda":
        try:
            importlib.import_module("triton")
        except ImportError:
            pass


def pretrain_schedule_of(conf: SaccadeConf) -> Schedule:
    """Build ``runner.Schedule`` in pretrain step units from ``SaccadeConf``."""
    advance_dt = conf.data.batch_size * conf.data.pretrain_k_gaze * conf.time.frame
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


def save_pretrained_vae_pa(
    path_dir: Path,
    *,
    vae: PatchVAE,
    pa_encoder: PAEncoder,
    pa_predictor: PAPredictor,
    conf: SaccadeConf,
    meta: Mapping[str, Any] | None = None,
    filename_stem: str = _BUNDLE_STEM,
) -> tuple[Path, Path]:
    """Atomically save a ``PatchVAE + PAEncoder + PAPredictor`` bundle and metadata JSON.

    Strips ``_orig_mod.`` prefixes and converts all parameter/buffer tensors to
    CPU contiguous tensors so compiled or ``channels_last`` models save cleanly.
    """
    out_dir = Path(path_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_vae = _unwrap_module(vae)
    raw_enc = _unwrap_module(pa_encoder)
    raw_pred = _unwrap_module(pa_predictor)

    git_sha, mujou_sha = _repo_shas()
    variable = bool(conf.data.pretrain_variable_fovea)
    r_bounds = (
        [float(conf.data.pretrain_r_min), float(conf.data.pretrain_r_max)]
        if variable
        else [float(conf.data.retention_radius), float(conf.data.retention_radius)]
    )
    big_r_bounds = (
        [float(conf.data.pretrain_big_r_min), float(conf.data.pretrain_big_r_max)]
        if variable
        else [float(conf.data.cutoff_radius), float(conf.data.cutoff_radius)]
    )
    pred_heads = (
        int(cast(int, raw_pred.blocks[0]._heads))
        if len(raw_pred.blocks) > 0
        else int(conf.model.pa_pred_heads)
    )

    bundle_meta: dict[str, Any] = {
        "format_version": BUNDLE_FORMAT_VERSION,
        "patch_size": int(raw_vae.patch),
        "in_channels": int(raw_vae.in_channels),
        "vae_latent_dim": int(raw_vae.channels),
        "vae_width": int(raw_vae.width),
        "pa_dim": int(raw_enc.width),
        "pa_depth": int(raw_enc.depth),
        "pa_heads": int(raw_enc.heads),
        "pa_mask_token": raw_enc.embed.mask_token is not None,
        "pa_pred_dim": int(raw_pred.out.in_features),
        "pa_pred_depth": len(raw_pred.blocks),
        "pa_pred_heads": pred_heads,
        "out_size": int(conf.data.out_size),
        "foveation_mode": "random_r_R" if variable else "fixed",
        "r_bounds": r_bounds,
        "R_bounds": big_r_bounds,
        "retention_radius": float(conf.data.retention_radius),
        "cutoff_radius": float(conf.data.cutoff_radius),
        "frame": 0,
        "t": 0.0,
        "group": None,
        "seed": int(conf.seed),
        "mujou_sha": mujou_sha,
        "git_sha": git_sha,
    }
    if meta is not None:
        bundle_meta.update(dict(meta))

    payload: dict[str, Any] = {
        "format_version": BUNDLE_FORMAT_VERSION,
        "vae": _clean_state_dict(raw_vae),
        "pa_encoder": _clean_state_dict(raw_enc),
        "pa_predictor": _clean_state_dict(raw_pred),
        "meta": bundle_meta,
    }

    pt_path = out_dir / f"{filename_stem}.pt"
    meta_path = out_dir / f"{filename_stem}.meta.json"
    with atomic_open(pt_path) as f:
        torch.save(payload, f)
    meta_bytes = (json.dumps(bundle_meta, indent=2) + "\n").encode()
    with atomic_open(meta_path) as f:
        f.write(meta_bytes)
    return pt_path, meta_path


def load_pretrained_vae_pa(
    path: Path | str,
    *,
    vae: PatchVAE,
    pa_encoder: PAEncoder | None = None,
    pa_predictor: PAPredictor | None = None,
    conf: SaccadeConf | None = None,
    strict: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Validate and load a pretrained ``PatchVAE + PA`` bundle into target modules.

    Accepts either a bundle directory (resolving ``<dir>/pretrained_vae_pa.pt``)
    or a ``.pt`` file path, reading the sidecar ``.meta.json`` when present.
    Raises a structured ``ValueError`` listing every mismatched field on any
    format or architecture discrepancy.
    """
    src_path = Path(path)
    pt_path = src_path / f"{_BUNDLE_STEM}.pt" if src_path.is_dir() else src_path
    if not pt_path.is_file():
        raise FileNotFoundError(f"pretrained bundle not found: {pt_path}")

    payload = torch.load(pt_path, map_location=map_location, weights_only=True)
    meta_path = pt_path.with_suffix(".meta.json")
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
    else:
        meta = dict(payload.get("meta", {}))

    fmt = payload.get("format_version", meta.get("format_version"))
    if fmt != BUNDLE_FORMAT_VERSION:
        raise ValueError(
            f"unsupported pretrained bundle format_version {fmt!r}, "
            f"expected {BUNDLE_FORMAT_VERSION}"
        )

    raw_vae = _unwrap_module(vae)
    raw_enc = _unwrap_module(pa_encoder) if pa_encoder is not None else None
    raw_pred = _unwrap_module(pa_predictor) if pa_predictor is not None else None

    checks: list[tuple[str, Any, Any]] = [
        ("patch_size", meta.get("patch_size"), int(raw_vae.patch)),
        ("in_channels", meta.get("in_channels"), int(raw_vae.in_channels)),
        ("vae_latent_dim", meta.get("vae_latent_dim"), int(raw_vae.channels)),
        ("vae_width", meta.get("vae_width"), int(raw_vae.width)),
    ]
    if raw_enc is not None:
        checks.extend(
            [
                ("pa_dim", meta.get("pa_dim"), int(raw_enc.width)),
                ("pa_depth", meta.get("pa_depth"), int(raw_enc.depth)),
                ("pa_heads", meta.get("pa_heads"), int(raw_enc.heads)),
            ]
        )
        if "pa_mask_token" in meta:
            checks.append(
                (
                    "pa_mask_token",
                    bool(meta.get("pa_mask_token")),
                    raw_enc.embed.mask_token is not None,
                )
            )
    if raw_pred is not None:
        pred_heads = (
            int(cast(int, raw_pred.blocks[0]._heads))
            if len(raw_pred.blocks) > 0
            else None
        )
        checks.extend(
            [
                ("pa_pred_dim", meta.get("pa_pred_dim"), int(raw_pred.out.in_features)),
                ("pa_pred_depth", meta.get("pa_pred_depth"), len(raw_pred.blocks)),
                ("pa_pred_heads", meta.get("pa_pred_heads"), pred_heads),
            ]
        )
    if conf is not None:
        checks.append(("out_size", meta.get("out_size"), int(conf.data.out_size)))

    mismatches = [
        f"{field}: bundle={expected!r} vs target={actual!r}"
        for field, expected, actual in checks
        if expected != actual
    ]
    if mismatches:
        raise ValueError(
            "pretrained bundle architecture mismatch: " + "; ".join(mismatches)
        )

    raw_vae.load_state_dict(_strip_orig_mod_keys(payload["vae"]), strict=strict)
    if raw_enc is not None:
        raw_enc.load_state_dict(
            _strip_orig_mod_keys(payload["pa_encoder"]), strict=strict
        )
    if raw_pred is not None:
        raw_pred.load_state_dict(
            _strip_orig_mod_keys(payload["pa_predictor"]), strict=strict
        )
    return dict(meta)


def _resolve_pretrain_sources(
    conf: SaccadeConf,
) -> tuple[VideoFrameSource, VideoFrameSource]:
    d = conf.data
    if d.source == "synthetic":
        tr: VideoFrameSource = SyntheticVideoSource(
            d.synthetic_frames,
            height=d.src_height,
            width=d.src_width,
            seed=conf.seed + 100,
        )
        ev: VideoFrameSource = SyntheticVideoSource(
            d.synthetic_eval_frames,
            height=d.src_height,
            width=d.src_width,
            seed=conf.seed + 999,
        )
        return tr, ev
    if d.source == "div2k":
        root = div2k_data_root(d.div2k.data_version)
        return open_video_source(root, d.div2k.train_split), open_video_source(
            root, d.div2k.valid_split
        )
    if d.source == "lsdir":
        root = lsdir_data_root(d.lsdir.data_version)
        return open_video_source(root, d.lsdir.train_split), open_video_source(
            root, d.lsdir.valid_split
        )
    root = tours_data_root(d.tours.data_version)
    held = d.tours.held_out
    tr_names = train_videos(root, held_out=held)
    return open_video_source(root, tr_names[0]), open_video_source(root, held)


def _read_job_group(run_dir: Path) -> str | None:
    job_path = run_dir / "job.json"
    if not job_path.is_file():
        return None
    try:
        data = json.loads(job_path.read_text())
        group = data.get("group")
        return str(group) if group is not None else None
    except OSError, ValueError:
        return None


class PretrainBuilt:
    """Live ``pretrain_vae_pa`` training and evaluation run."""

    def __init__(
        self,
        conf: SaccadeConf,
        run_dir: Path,
        resume: Mapping[str, Any] | None,
        *,
        train_source: VideoFrameSource | None = None,
        eval_source: VideoFrameSource | None = None,
    ) -> None:
        if conf.data.source == "lsdir" and conf.data.lsdir.valid_split == "valid":
            raise ValueError(
                "PretrainBuilt refuses valid_split='valid' "
                "(DIV2K_valid_HR is isolated until Stage P3); "
                "set data.lsdir.valid_split=div2k_train"
            )

        self.conf = conf
        self._run_dir = Path(run_dir)
        self._group = _read_job_group(self._run_dir)
        self._dev = torch.device(conf.device)
        self._schedule = pretrain_schedule_of(conf)
        self._dt_step = conf.time.frame
        self._beta = conf.model.beta
        self._amp_bf16 = conf.model.precision == "bf16"
        self._use_channels_last = self._dev.type == "cuda"

        if self._dev.type == "cuda" and torch.are_deterministic_algorithms_enabled():
            setattr(torch.utils.deterministic, "fill_uninitialized_memory", False)

        if train_source is None or eval_source is None:
            tr_resolved, ev_resolved = _resolve_pretrain_sources(conf)
            tr_source = tr_resolved if train_source is None else train_source
            ev_source = ev_resolved if eval_source is None else eval_source
        else:
            tr_source = train_source
            ev_source = eval_source
        self._train_source = tr_source
        self._eval_source = ev_source

        self.vae = build_vae(
            seed=conf.seed,
            device=conf.device,
            patch=conf.model.vae_patch,
            channels=conf.model.vae_channels,
            width=conf.model.vae_width,
        )
        self.pa_encoder, self.pa_predictor = build_pa(
            seed=conf.seed + 1,
            device=conf.device,
            dim_in=4 * conf.model.vae_channels,
            grid=PA_GRID,
            width=conf.model.pa_width,
            heads=conf.model.pa_heads,
            depth=conf.model.pa_depth,
            pred_width=conf.model.pa_pred_width,
            pred_heads=conf.model.pa_pred_heads,
            pred_depth=conf.model.pa_pred_depth,
            mask_token=conf.model.pa_mask_token,
            checkpoint_blocks=conf.model.pa_checkpoint,
            param=conf.model.param,
        )
        if resume is None and conf.model.init_vae_pa_from is not None:
            load_pretrained_vae_pa(
                conf.model.init_vae_pa_from,
                vae=self.vae,
                pa_encoder=self.pa_encoder,
                pa_predictor=self.pa_predictor,
                conf=conf,
                map_location=self._dev,
            )

        if self._use_channels_last:
            self.vae.encoder.to(memory_format=torch.channels_last)
            self.vae.decoder.to(memory_format=torch.channels_last)

        n_glimpses = conf.data.batch_size * conf.data.pretrain_k_gaze
        advance_dt = n_glimpses * conf.time.frame
        decay_steps = (
            conf.optim.pretrain_decay_steps
            if conf.optim.pretrain_decay_steps > 0
            else max(1, self._schedule.units)
        )
        vae_warmup_steps = (
            round(conf.optim.vae_warmup_s / advance_dt)
            if conf.optim.vae_warmup_s > 0.0
            else 0
        )
        pa_warmup_steps = (
            round(conf.optim.pa_warmup_s / advance_dt)
            if conf.optim.pa_warmup_s > 0.0
            else 0
        )
        opts_cfg = make_pretrain_optimizers(
            vae=self.vae,
            pa_encoder=self.pa_encoder,
            pa_predictor=self.pa_predictor,
            pretrain_optim=conf.optim.pretrain_optim,
            tau=conf.optim.tau,
            vae_tau=conf.optim.vae_tau,
            pa_tau=conf.optim.pa_tau,
            tau_m=conf.optim.tau_m,
            tau_v=conf.optim.tau_v,
            eps=conf.optim.eps,
            weight_decay=conf.optim.weight_decay,
            time_scale=float(n_glimpses),
            vae_warmup_s=conf.optim.vae_warmup_s,
            pa_warmup_s=conf.optim.pa_warmup_s,
            param=conf.model.param,
            step_dt=conf.time.frame,
            lr=conf.optim.pretrain_lr,
            decay_steps=decay_steps,
            min_lr=conf.optim.pretrain_min_lr,
            clip=conf.optim.pretrain_clip,
            vae_warmup_steps=vae_warmup_steps,
            pa_warmup_steps=pa_warmup_steps,
        )
        self._vae_params = [p for p in self.vae.parameters() if p.requires_grad]
        self._pa_enc_params = [
            p for p in self.pa_encoder.parameters() if p.requires_grad
        ]
        self._pa_pred_params = [
            p for p in self.pa_predictor.parameters() if p.requires_grad
        ]
        self._opts: dict[str, BoundOptimizer] = {
            "vae": opts_cfg["vae"].bind(self._vae_params),
            "pa_enc": opts_cfg["pa_enc"].bind(self._pa_enc_params),
            "pa_pred": opts_cfg["pa_pred"].bind(self._pa_pred_params),
        }

        self._prefetcher = PretrainBatchPrefetcher(
            tr_source,
            batch_size=conf.data.batch_size,
            device=self._dev,
            seed=conf.seed,
            shuffle=conf.data.shuffle,
        )
        self._gpu_gen = torch.Generator(device=self._dev).manual_seed(
            conf.seed + NOISE_SEED
        )
        # [elbo, nll, kl, sq, pa_loss, chunks, patches]
        self._gpu_acc = torch.zeros(7, dtype=torch.float64, device=self._dev)
        self._kl_ch_acc = torch.zeros(
            conf.model.vae_channels, dtype=torch.float64, device=self._dev
        )
        self._step = 0
        self._best_pa_val_rel = math.inf
        self._last_obs_dev: Tensor | None = None

        self._vae_mb_fn, self._pa_mb_fn = self._build_step_fns()

        if resume is not None:
            h = resume["host"]
            for name, mod in self.modules().items():
                mod.load_state_dict(h["modules"][name])
            for name, opt in self._opts.items():
                opt.load_state_dict(h["opts"][name])
            self._prefetcher.load_state_dict(h["prefetcher"])
            self._gpu_gen.set_state(h["gpu_gen"].cpu())
            self._gpu_acc.copy_(h["gpu_acc"].to(self._dev))
            self._kl_ch_acc.copy_(h["kl_ch_acc"].to(self._dev))
            self._step = int(h["step"])
            self._best_pa_val_rel = float(h["best_pa_val_rel"])
            self._last_obs_dev = (
                None if h["last_obs"] is None else h["last_obs"].to(self._dev)
            )

    def _build_step_fns(self) -> tuple[Callable[..., Any], Callable[..., Tensor]]:
        vae = self.vae
        pa_encoder = self.pa_encoder
        pa_predictor = self.pa_predictor
        dev = self._dev
        amp_bf16 = self._amp_bf16
        use_channels_last = self._use_channels_last
        beta = self._beta
        dt = vae.log_sigma.dtype

        def vae_mb_fn(
            obs_mb: Tensor, u_mb: Tensor, eps_mb: Tensor
        ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
            b, _, h, w = obs_mb.shape
            p, c = vae.patch, vae.channels
            gh, gw = h // p, w // p
            d_vals = 3 * h * w
            with _autocast_ctx(dev, amp_bf16):
                xf = obs_mb.to(dt) / 255.0
                patches = (
                    xf.reshape(b, 3, gh, p, gw, p)
                    .permute(0, 2, 4, 1, 3, 5)
                    .reshape(b * gh * gw, 3, p, p)
                )
                if use_channels_last:
                    patches = patches.to(memory_format=torch.channels_last)
                out = vae.encoder(patches).reshape(b, gh, gw, 2 * c)
                mu_raw, lv_raw = out[..., :c], out[..., c:]
            mu, logvar = mu_raw.to(dt), lv_raw.to(dt)
            z = mu + (0.5 * logvar).exp() * eps_mb
            with _autocast_ctx(dev, amp_bf16):
                y_dec = vae.decoder[0](z.reshape(-1, c))
                y_dec = vae.decoder[1](y_dec)
                if use_channels_last:
                    y_dec = y_dec.to(memory_format=torch.channels_last)
                for layer in vae.decoder[2:]:
                    y_dec = layer(y_dec)
                y_hat = (
                    y_dec.reshape(b, gh, gw, 3, p, p)
                    .permute(0, 3, 1, 4, 2, 5)
                    .reshape(b, 3, h, w)
                    .to(dt)
                )
            y_pix = (obs_mb.to(dt) + u_mb) / LEVELS
            nll_b = gauss_nll(y_pix, y_hat, vae.log_sigma)
            kl_el = gauss_kl(mu, logvar)
            kl_b = kl_el.flatten(1).sum(1)
            loss_b = (
                nll_b
                if beta == 0.0
                else (nll_b + kl_b if beta == 1.0 else nll_b + beta * kl_b)
            )
            elbo_b = loss_b / d_vals
            sq_b = (y_pix - y_hat.detach()).square().flatten(1).sum(1)
            kl_ch = kl_el.detach().flatten(0, -2).sum(0)
            return (
                elbo_b.sum(),
                nll_b.detach().sum(),
                kl_b.detach().sum(),
                sq_b.detach().sum(),
                kl_ch,
                merge(mu.detach()),
            )

        def pa_mb_fn(y_mb: Tensor, hid_mb: Tensor) -> Tensor:
            with _autocast_ctx(dev, amp_bf16):
                h_enc = pa_encoder(y_mb, hid_mb).to(dt)
                h_ctx = torch.where(hid_mb[..., None], 0.0, h_enc)
                y_pred = pa_predictor(h_ctx, hid_mb).to(dt)
            sq_pa = (y_pred - y_mb).square().mean(-1)
            per_pa = torch.where(hid_mb, sq_pa, 0.0).sum(1) / hid_mb.sum(1).clamp(min=1)
            return per_pa.sum()

        if self.conf.model.compile_model:
            _prepare_compile_runtime(dev)
            return torch.compile(vae_mb_fn), torch.compile(pa_mb_fn)
        return vae_mb_fn, pa_mb_fn

    def _bundle_meta(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "frame": self._step,
            "t": self._schedule.t(self._step),
            "group": self._group,
        }
        if extra is not None:
            meta.update(dict(extra))
        return meta

    def _save_bundle(
        self,
        path_dir: Path,
        *,
        filename_stem: str = _BUNDLE_STEM,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> tuple[Path, Path]:
        return save_pretrained_vae_pa(
            path_dir,
            vae=self.vae,
            pa_encoder=self.pa_encoder,
            pa_predictor=self.pa_predictor,
            conf=self.conf,
            meta=self._bundle_meta(extra_meta),
            filename_stem=filename_stem,
        )

    @property
    def schedule(self) -> Schedule:
        return self._schedule

    def advance(self) -> None:
        d = self.conf.data
        m = self.conf.model
        b_img = d.batch_size
        k_gaze = d.pretrain_k_gaze
        out_sz = d.out_size
        n_total = b_img * k_gaze
        mb = d.glimpse_micro_batch
        vae_grid = out_sz // m.vae_patch
        vae_ch = m.vae_channels
        dt = self.vae.log_sigma.dtype

        imgs_f = self._prefetcher.next_batch()
        a = (
            torch.rand(
                (b_img, k_gaze, 2),
                generator=self._gpu_gen,
                dtype=torch.float32,
                device=self._dev,
            )
            * 2.0
            - 1.0
        )
        focus = action_to_focus(a, (d.src_width, d.src_height))
        if d.pretrain_variable_fovea:
            r_bk = d.pretrain_r_min + (
                d.pretrain_r_max - d.pretrain_r_min
            ) * torch.rand(
                (b_img, k_gaze),
                generator=self._gpu_gen,
                dtype=torch.float32,
                device=self._dev,
            )
            log_min = math.log(d.pretrain_big_r_min)
            log_max = math.log(d.pretrain_big_r_max)
            big_r_bk = torch.exp(
                log_min
                + (log_max - log_min)
                * torch.rand(
                    (b_img, k_gaze),
                    generator=self._gpu_gen,
                    dtype=torch.float32,
                    device=self._dev,
                )
            )
            warped = focus_resize_variable(
                imgs_f,
                focus,
                r_bk,
                big_r_bk,
                (out_sz, out_sz),
                validate=False,
            )
        else:
            warped = focus_resize_multi(
                imgs_f,
                focus,
                retention_radius=d.retention_radius,
                cutoff_radius=d.cutoff_radius,
                out_size=(out_sz, out_sz),
            )
        obs_u8 = (
            (warped * 255.0)
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
            .reshape(n_total, 3, out_sz, out_sz)
        )
        self._last_obs_dev = obs_u8[: min(8, n_total)].detach()

        u = torch.rand(
            (n_total, 3, out_sz, out_sz),
            generator=self._gpu_gen,
            dtype=dt,
            device=self._dev,
        )
        eps = torch.randn(
            (n_total, vae_grid, vae_grid, vae_ch),
            generator=self._gpu_gen,
            dtype=dt,
            device=self._dev,
        )
        pa_hidden = draw_spatial_rect_masks_gpu(
            n_total,
            grid=PA_GRID,
            mode=d.pa_mask_mode,
            generator=self._gpu_gen,
            device=self._dev,
        )

        # 1. Stage 1 VAE (micro-batched across B_img * K_gaze glimpses).
        g_vae_sum: list[Tensor] | None = None
        elbo_tot = torch.zeros((), dtype=dt, device=self._dev)
        nll_tot = torch.zeros((), dtype=dt, device=self._dev)
        kl_tot = torch.zeros((), dtype=dt, device=self._dev)
        sq_tot = torch.zeros((), dtype=dt, device=self._dev)
        kl_ch_tot = torch.zeros((vae_ch,), dtype=dt, device=self._dev)
        y_tok_chunks: list[Tensor] = []

        for start in range(0, n_total, mb):
            end = min(start + mb, n_total)
            elbo_s, nll_s, kl_s, sq_s, kl_ch_s, y_mb = self._vae_mb_fn(
                obs_u8[start:end], u[start:end], eps[start:end]
            )
            if self._vae_params:
                g_mb = torch.autograd.grad(
                    elbo_s, self._vae_params, materialize_grads=True
                )
                if g_vae_sum is None:
                    g_vae_sum = list(g_mb)
                else:
                    for acc, g in zip(g_vae_sum, g_mb, strict=True):
                        acc.add_(g)
            elbo_tot = elbo_tot + elbo_s.detach()
            nll_tot = nll_tot + nll_s
            kl_tot = kl_tot + kl_s
            sq_tot = sq_tot + sq_s
            kl_ch_tot = kl_ch_tot + kl_ch_s
            y_tok_chunks.append(y_mb)

        g_vae = [g / n_total for g in g_vae_sum] if g_vae_sum is not None else []
        y_tok = (
            y_tok_chunks[0] if len(y_tok_chunks) == 1 else torch.cat(y_tok_chunks, 0)
        )

        # 2. Stage 2 PA (micro-batched over detached VAE tokens).
        pa_params = [*self._pa_enc_params, *self._pa_pred_params]
        pa_grads_sum: list[Tensor] | None = None
        pa_tot = torch.zeros((), dtype=dt, device=self._dev)

        for start in range(0, n_total, mb):
            end = min(start + mb, n_total)
            pa_s = self._pa_mb_fn(y_tok[start:end], pa_hidden[start:end])
            if pa_params:
                g_mb = torch.autograd.grad(pa_s, pa_params, materialize_grads=True)
                if pa_grads_sum is None:
                    pa_grads_sum = list(g_mb)
                else:
                    for acc, g in zip(pa_grads_sum, g_mb, strict=True):
                        acc.add_(g)
            pa_tot = pa_tot + pa_s.detach()

        n_enc_p = len(self._pa_enc_params)
        g_pa_all = (
            [g / n_total for g in pa_grads_sum] if pa_grads_sum is not None else []
        )
        g_pa_enc = g_pa_all[:n_enc_p]
        g_pa_pred = g_pa_all[n_enc_p:]

        # 3. Simultaneous optimizer steps and GPU-only metric accumulation.
        self._opts["vae"].step_(g_vae, self._dt_step)
        self._opts["pa_enc"].step_(g_pa_enc, self._dt_step)
        self._opts["pa_pred"].step_(g_pa_pred, self._dt_step)

        self._gpu_acc[0].add_(elbo_tot.to(torch.float64) / n_total)
        self._gpu_acc[1].add_(nll_tot.to(torch.float64) / n_total)
        self._gpu_acc[2].add_(kl_tot.to(torch.float64) / n_total)
        self._gpu_acc[3].add_(sq_tot.to(torch.float64) / n_total)
        self._gpu_acc[4].add_(pa_tot.to(torch.float64) / n_total)
        self._gpu_acc[5].add_(1.0)
        self._gpu_acc[6].add_(float(n_total * vae_grid * vae_grid))
        self._kl_ch_acc.add_(kl_ch_tot.to(torch.float64))

        self._step += 1
        s = self._schedule
        if (bool(s.ckpt) and self._step % s.ckpt == 0) or self._step in s.ckpt_at:
            t_cur = s.t(self._step)
            self._save_bundle(self._run_dir / "ckpt" / f"{t_cur:09.1f}")

    def log(self) -> dict[str, float | None]:
        acc = self._gpu_acc.detach().cpu().tolist()
        kl_ch = self._kl_ch_acc.detach().cpu()
        self._gpu_acc.zero_()
        self._kl_ch_acc.zero_()
        elbo, nll, kl, sq, pa_loss, chunks, patches = acc
        if not chunks:
            return dict.fromkeys(
                ["elbo", "nll", "kl", "sq", "pa_loss", "used", "log_sigma"]
            )
        kl_mean = kl_ch / max(patches, 1.0)
        used = float((kl_mean > 0.01).sum().item())
        return {
            "elbo": elbo / chunks,
            "nll": nll / chunks,
            "kl": kl / chunks,
            "sq": sq / chunks,
            "pa_loss": pa_loss / chunks,
            "used": used,
            "log_sigma": float(self.vae.log_sigma.detach()),
        }

    def rows(self) -> dict[str, list[dict[str, Any]]]:
        return {}

    def evaluate(self, split: str) -> dict[str, float]:
        del split
        row = evaluate_pretrain_pa(
            self.conf,
            vae=self.vae,
            pa_encoder=self.pa_encoder,
            pa_predictor=self.pa_predictor,
            eval_source=self._eval_source,
            pa_mask_mode=self.conf.data.pa_mask_mode,
            out_dir=None,
        )
        pa_val_rel = row["pa_val_rel"]
        row["objective"] = pa_val_rel
        if math.isfinite(pa_val_rel) and pa_val_rel < self._best_pa_val_rel:
            self._best_pa_val_rel = pa_val_rel
            self._save_bundle(
                self._run_dir,
                filename_stem=f"{_BUNDLE_STEM}_best",
                extra_meta={"pa_val_rel": pa_val_rel},
            )
        return row

    def diverged(self, row: Mapping[str, float]) -> str | None:
        bad = [k for k, x in row.items() if not math.isfinite(x)]
        return f"{', '.join(bad)} not finite" if bad else None

    def objective(
        self, row: Mapping[str, Any] | None, *, diverged: bool
    ) -> float | None:
        if diverged or row is None:
            return None
        return row.get("objective", row.get("pa_val_rel"))

    def modules(self) -> dict[str, nn.Module]:
        return {
            "vae": self.vae,
            "pa_enc": self.pa_encoder,
            "pa_pred": self.pa_predictor,
        }

    def visualize(self, out: Path) -> None:
        if self._last_obs_dev is None:
            return
        out.mkdir(parents=True, exist_ok=True)
        write_png(out / "recon.png", vae_picture(self.vae, self._last_obs_dev))

    def resume_state(self) -> tuple[Mapping[str, Any], dict[str, Any]]:
        host: dict[str, Any] = {
            "modules": {
                name: _clean_state_dict(mod) for name, mod in self.modules().items()
            },
            "opts": {name: opt.state_dict() for name, opt in self._opts.items()},
            "prefetcher": self._prefetcher.state_dict(),
            "gpu_gen": self._gpu_gen.get_state().cpu(),
            "gpu_acc": self._gpu_acc.detach().cpu().clone(),
            "kl_ch_acc": self._kl_ch_acc.detach().cpu().clone(),
            "step": self._step,
            "best_pa_val_rel": self._best_pa_val_rel,
            "last_obs": (
                None
                if self._last_obs_dev is None
                else self._last_obs_dev.detach().cpu().clone()
            ),
        }
        return {}, host

    def final(self) -> dict[str, dict[str, Any]]:
        self._save_bundle(self._run_dir, filename_stem=_BUNDLE_STEM)
        if len(self._eval_source) < 2:
            return {}
        row = evaluate_pretrain_pa(
            self.conf,
            vae=self.vae,
            pa_encoder=self.pa_encoder,
            pa_predictor=self.pa_predictor,
            eval_source=self._eval_source,
            pa_mask_mode=self.conf.data.pa_mask_mode,
            out_dir=self._run_dir / "pretrain_eval",
        )
        return {"pretrain_eval": row}

    def close(self) -> None:
        self._prefetcher.close()


class PretrainProgram:
    """``runner.Program`` for ``program='pretrain_vae_pa'``."""

    def build(
        self, conf: SaccadeConf, run_dir: Path, resume: Mapping[str, Any] | None
    ) -> PretrainBuilt:
        return PretrainBuilt(conf, run_dir, resume)


PROGRAM = PretrainProgram()
