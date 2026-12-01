"""Visualizations of TubeletVAE -> PA predictions, recon quality, and +/-10.4 s horizon
(Panels A-D for the interactive visualization page ``exp/vision/viz-vae-pa.html``).

Panels:
- Panel A: 24 diverse held-out Zurich scenes (frame 0) comparing Ground Truth,
  ``t8c8`` flagship, and ``t16c32`` reconstructions + per-scene PSNR / MSE.
- Panel B: ``PAPredictor`` VAE-decoded predictions (``tok_vae.unmerge`` ->
  ``vae.decode``) across future (``+0.8s..+6.4s``, ``kind=0``), past
  (``-0.8s..-6.4s``, ``kind=1``), and spatial tube completion (``kind=2``).
- Panel C: ``+/-10.4s`` (``Delta in [-13, +13]`` stacks at ``0.8 s``/stack) forecast
  strips comparing Ground Truth, ``PAPredictor``, Ridge Linear, and 2-layer
  ``minGRU`` (whitened ``k=64`` VAE tokens inverted back via exact PCA/whitener
  inverse projection), plus ``R_copy`` / ``R_clim`` / MSE error curves and PC1-PC4
  trajectories for both VAE and PA codes.
- Panel D: Pillar 3 half-screen spatial completion (``left -> right``,
  ``top -> bottom``) with strictly zero opposite-half input leakage, decoded
  through ``tok_vae.unmerge`` + ``vae.decode``.
"""

import argparse
import base64
import io
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw
from torch import Tensor

from exp.lib.gru_dyn import GRUConf, GRUPredictor, SeqSet, fit_gru, predict_at, seq_set
from exp.lib.midpoint import Whitener
from exp.lib.provenance import configure_determinism
from exp.lib.tours.stacks import tours_root
from exp.lib.tours.walking_tours import videos
from exp.lib.video_io import U8Reader
from exp.vision import fnd_dyn, pa, tok_vae
from exp.vision.dyn_eval import split_videos
from exp.vision.eval import BATCH, PCA_SEED
from exp.vision.fill_eval import FillConf
from exp.vision.fnd_dyn import FndConf
from exp.vision.fnd_guard import half_keep
from exp.vision.geom_eval import GeomConf
from exp.vision.jepa import JEPAModules
from exp.vision.jepa_eval import PCACode
from exp.vision.schema.run import RunConf
from exp.vision.tok_vae import TubeletVAE
from exp.vision.width_eval import WidthConf, sets_and_ref

HORIZON_LAGS: tuple[int, ...] = tuple(range(1, 14))  # 1..13 stacks = 0.8..10.4 s
PANEL_B_LAGS: tuple[int, ...] = (1, 2, 4, 8)  # trained G2 cross-stack lags: 0.8..6.4 s
PANEL_C_DISPLAY_DELTAS: tuple[int, ...] = (
    -13,
    -10,
    -8,
    -4,
    -2,
    -1,
    0,
    1,
    2,
    4,
    8,
    10,
    13,
)

CONF_DEFAULT = "/nas/geson/mujou-exp/runs/v18c-long/v18c-lr1e-4-lam0.5-r0.5-s0"
SETS_DEFAULT = "/nas/geson/mujou-exp/runs/v18c-tlin"
DATA_VERSION_DEFAULT = "5e80d07769f5"


@dataclass(frozen=True)
class LoadedModel:
    label: str
    conf: RunConf
    settings: dict[str, Any]
    vae: TubeletVAE
    mods: JEPAModules
    pullback: bool
    grid: int
    times: int
    heads: int
    causal: bool
    final_ln: bool


def load_model(ckpt_path: Path, label: str, device: str) -> LoadedModel:
    """Load a joint VAE + PA checkpoint in FP32 eval mode."""
    conf, settings, vae, mods = pa.load(ckpt_path, device)
    times = int(settings.get("times", conf.data.tours.frames // tok_vae.TUBELET))
    return LoadedModel(
        label=label,
        conf=conf,
        settings=settings,
        vae=vae,
        mods=mods,
        pullback=bool(settings.get("pullback", False)),
        grid=pa.SIZE // vae.shape.patch,
        times=times,
        heads=conf.model.head_count,
        causal=bool(settings.get("causal", False)),
        final_ln=bool(settings.get("final_ln", True)),
    )


def whiten_invert(wh: Whitener, w: Tensor) -> Tensor:
    """Invert ``wh.white`` back to the ambient code space:
    $\\hat z = \\mu + (w \\odot \\sqrt{\\lambda + \\epsilon}) U_k^\\top$."""
    scale = (wh.values.to(w.device) + wh.eps).sqrt()
    y = w.double() * scale
    basis = wh.basis.to(w.device)
    mean = wh.mean.to(w.device)
    return (mean + y @ basis.T).float()


@torch.no_grad()
def decode_tokens(
    vae: TubeletVAE,
    tokens: Tensor,
    *,
    grid: int,
    pullback: bool = False,
) -> Tensor:
    """Decode PA tokens ``(B, |Ω|, 32)`` via ``tok_vae.unmerge`` and
    ``vae.decode`` -> ``(B, 2T, 3, H, W)`` float32 in ``[0, 1]``."""
    z = tok_vae.unmerge(tokens.to(vae.log_sigma.dtype), grid)
    if pullback:
        z = z / pa.pullback_scale(vae)
    return vae.decode(z).clamp(0.0, 1.0).float()


def psnr_per_sample(pred: Tensor, target: Tensor) -> Tensor:
    """Compute per-sample PSNR (dB) on images scaled to ``[0, 1]``."""
    mse = (pred.float() - target.float()).square().flatten(1).mean(1)
    return -10.0 * torch.log10(mse.clamp(min=1e-10))


def _token_mask_to_pixel_mask(mask_2d: Tensor, height: int, width: int) -> Tensor:
    """Expand ``(T, 8, 8)`` boolean token mask to ``(2T, 1, H, W)`` pixel mask."""
    t, gh, gw = mask_2d.shape
    frames_per_t = tok_vae.TUBELET
    m = (
        mask_2d.repeat_interleave(frames_per_t, dim=0)
        .repeat_interleave(height // gh, dim=1)
        .repeat_interleave(width // gw, dim=2)
    )
    return m[:, None, :, :]


def mask_overlay(frames: Tensor, hidden_tokens: Tensor, *, times: int = 4) -> Tensor:
    """Visually mark masked positions on ``frames`` ``(n_f, 3, H, W)`` in
    ``[0, 1]`` with a darkened slate tint so hidden patches are clear."""
    n_f, _, h, w = frames.shape
    g = math.isqrt(hidden_tokens.numel() // times)
    px_mask = _token_mask_to_pixel_mask(hidden_tokens.reshape(times, g, g).cpu(), h, w)[
        :n_f
    ].expand(-1, 3, -1, -1)
    tint = torch.tensor([0.16, 0.22, 0.28], dtype=frames.dtype).view(1, 3, 1, 1)
    dimmed = frames.cpu().float() * 0.22 + tint * 0.78
    return torch.where(px_mask, dimmed, frames.cpu().float()).clamp(0.0, 1.0)


@torch.no_grad()
def predict_pa_g2(
    model: LoadedModel,
    x_ctx: Tensor,
    x_target: Tensor,
    *,
    ell: Tensor,
    enc_hidden: Tensor,
    pred_mask: Tensor | None = None,
    composite: bool = True,
) -> dict[str, Tensor]:
    """Run ``pa.pa_terms`` on ``(x_ctx, x_target)`` with strict zeroing at
    ``enc_hidden`` slots and decode predictions via ``tok_vae.unmerge`` ->
    ``vae.decode``."""
    dev = model.vae.log_sigma.device
    x_ctx_dev = x_ctx.to(dev)
    x_tgt_dev = x_target.to(dev)
    hid_dev = enc_hidden.to(dev)
    pm_dev = hid_dev if pred_mask is None else pred_mask.to(dev)

    mu_in = model.vae.posterior(x_ctx_dev)[0].detach()
    mu_tgt = model.vae.posterior(x_tgt_dev)[0].detach()
    w = pa.pullback_scale(model.vae) if model.pullback else None
    toks_in = tok_vae.merge(mu_in * w if w is not None else mu_in)
    toks_tgt = tok_vae.merge(mu_tgt * w if w is not None else mu_tgt)
    # Zero hidden input slots explicitly so no opposite-half/masked signal enters.
    toks_in_clean = torch.where(hid_dev[..., None], 0.0, toks_in)

    out = pa.pa_terms(
        model.mods,
        toks_in_clean,
        toks_tgt,
        hid_dev,
        heads=model.heads,
        times=model.times,
        ell=ell.to(dev),
        causal=model.causal,
        final_ln=model.final_ln,
        pred_mask=pm_dev,
    )
    preds = out["predictions"]
    scored_preds = (
        torch.where(pm_dev[..., None], preds, toks_tgt) if composite else preds
    )
    pred_frames = decode_tokens(
        model.vae, scored_preds, grid=model.grid, pullback=model.pullback
    ).cpu()
    recon_tgt = decode_tokens(
        model.vae, toks_tgt, grid=model.grid, pullback=model.pullback
    ).cpu()
    gt_frames = (x_target.float() + 0.5) / 256.0
    tok_err = ((preds - toks_tgt).square().mean(-1) * pm_dev).sum(1) / pm_dev.sum(
        1
    ).clamp(min=1)
    # Masked-pixel PSNR when spatial subset is masked, else full-frame PSNR.
    px_mask = _token_mask_to_pixel_mask(
        pm_dev[0].reshape(model.times, tok_vae.PA_GRID, tok_vae.PA_GRID).cpu(),
        gt_frames.shape[-2],
        gt_frames.shape[-1],
    )
    if bool((~pm_dev).any()):
        diff2 = (pred_frames - gt_frames).square() * px_mask[None]
        px_mse = diff2.flatten(1).sum(1) / (px_mask.sum() * 3).clamp(min=1)
        psnr = -10.0 * torch.log10(px_mse.clamp(min=1e-10))
    else:
        psnr = psnr_per_sample(pred_frames, gt_frames)
    return {
        "pred_tokens": preds.cpu(),
        "gt_tokens": toks_tgt.cpu(),
        "pred_frames": pred_frames,
        "recon_gt_frames": recon_tgt,
        "gt_frames": gt_frames,
        "token_mse": tok_err.cpu(),
        "psnr": psnr.cpu(),
    }


def select_diverse_indices(
    valid_mask: Tensor,
    count: int,
    *,
    edge_pad: int = 0,
    start_pad: int = 25,
) -> list[int]:
    """Deterministically pick ``count`` evenly-spaced indices where ``valid_mask``
    is True and ``start_eff <= idx < len - edge_pad`` (skipping video intro
    frames when enough length is available)."""
    n = len(valid_mask)
    idx = torch.arange(n)
    lo = start_pad if n >= start_pad + edge_pad + count else edge_pad
    lo = max(lo, edge_pad)
    ok = valid_mask.bool() & (idx >= lo) & (idx < n - edge_pad)
    cand = idx[ok].tolist()
    if not cand:
        ok = valid_mask.bool() & (idx >= edge_pad) & (idx < n - edge_pad)
        cand = idx[ok].tolist()
    if not cand:
        raise ValueError("no valid indices satisfy mask and edge_pad")
    if len(cand) <= count:
        return cand
    picks = torch.linspace(0, len(cand) - 1, count).round().long().tolist()
    return [cand[i] for i in picks]


def _tensor_to_pil(img: Tensor) -> Image.Image:
    """``(3, H, W)`` float in ``[0, 1]`` -> PIL RGB image."""
    arr = (img.clamp(0.0, 1.0).permute(1, 2, 0).cpu() * 255.0).round().to(torch.uint8)
    return Image.fromarray(arr.numpy(), mode="RGB")


def _pil_to_b64_jpeg(
    img: Image.Image, *, quality: int = 58, resize: tuple[int, int] | None = None
) -> str:
    if resize is not None and img.size != resize:
        img = img.resize(resize, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _strip_to_b64(
    frames: Sequence[Tensor],
    *,
    cell: int = 72,
    quality: int = 56,
    pad: int = 2,
    bg: tuple[int, int, int] = (24, 28, 36),
) -> str:
    """Pack a horizontal sequence of ``(3, H, W)`` images into one compact JPEG data URI."""
    w = len(frames) * cell + max(0, len(frames) - 1) * pad
    canvas = Image.new("RGB", (w, cell), bg)
    for idx, fr in enumerate(frames):
        tile = _tensor_to_pil(fr).resize((cell, cell), Image.Resampling.BILINEAR)
        canvas.paste(tile, (idx * (cell + pad), 0))
    return _pil_to_b64_jpeg(canvas, quality=quality)


def _abs_diff_vis(a: Tensor, b: Tensor, gain: float = 4.0) -> Tensor:
    """Amplified absolute difference mapped to warm inferno-like RGB ``[0, 1]``."""
    d = ((a - b).abs().mean(0, keepdim=True) * gain).clamp(0.0, 1.0)
    r = (d * 1.6).clamp(0.0, 1.0)
    g = ((d - 0.35) * 1.5).clamp(0.0, 1.0)
    b_ch = ((d - 0.7) * 2.0).clamp(0.0, 1.0)
    return torch.cat([r, g, b_ch], dim=0)


# -- Panel A: 24-scene Frame-0 Reconstruction ---------------------------------


@torch.no_grad()
def extract_panel_a(
    models: Sequence[LoadedModel],
    eval_src: U8Reader | Tensor,
    starts: Tensor,
    keep_mask: Tensor,
    *,
    count: int = 24,
    jpeg_cell: int = 64,
) -> tuple[dict[str, Any], Image.Image]:
    """Extract frame-0 reconstructions of ``count`` diverse Zurich scenes."""
    picks = select_diverse_indices(keep_mask, count)
    stacks = torch.stack([eval_src[int(starts[i]) : int(starts[i]) + 8] for i in picks])
    gt_f0 = (stacks[:, 0].float() + 0.5) / 256.0  # (N, 3, 128, 128)

    recons: dict[str, Tensor] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for m in models:
        dev = m.vae.log_sigma.device
        out_f0 = []
        for c in stacks.split(8):
            mu = m.vae.posterior(c.to(dev))[0]
            dec = m.vae.decode(mu).clamp(0.0, 1.0).cpu()
            out_f0.append(dec[:, 0])
        rec = torch.cat(out_f0)
        recons[m.label] = rec
        mse_all = (rec - gt_f0).square().flatten(1).mean(1)
        psnr_all = psnr_per_sample(rec, gt_f0)
        metrics[m.label] = {
            "mean_mse": float(mse_all.mean()),
            "mean_psnr": float(psnr_all.mean()),
            "per_scene_mse": [round(float(v), 6) for v in mse_all],
            "per_scene_psnr": [round(float(v), 2) for v in psnr_all],
        }

    # Build packed grid strips per row (4 rows x 6 scenes) for crisp inspection PNG & HTML.
    cols = 6
    rows = math.ceil(len(picks) / cols)
    n_models = len(models)
    row_blocks = 1 + n_models  # GT + each model per scene
    cell_png = 112
    w_png = cols * (cell_png * row_blocks + 8) + 20
    h_png = 44 + rows * (cell_png + 24)
    sheet = Image.new("RGB", (w_png, h_png), (18, 21, 28))
    draw = ImageDraw.Draw(sheet)
    labels_txt = " | ".join(["GT", *(m.label for m in models)])
    draw.text(
        (12, 12),
        f"Panel A: {len(picks)} Zurich Scenes Frame-0 ({labels_txt})",
        fill=(235, 240, 248),
    )

    scenes_json: list[dict[str, Any]] = []
    for s_idx, anc in enumerate(picks):
        r, c = divmod(s_idx, cols)
        x0 = 12 + c * (cell_png * row_blocks + 8)
        y0 = 40 + r * (cell_png + 24)
        t_sec = float(starts[anc]) * 0.1
        draw.text((x0, y0), f"#{s_idx + 1} t={t_sec:.1f}s", fill=(180, 195, 215))
        imgs_scene = [gt_f0[s_idx], *(recons[m.label][s_idx] for m in models)]
        for k, im in enumerate(imgs_scene):
            pil = _tensor_to_pil(im).resize(
                (cell_png, cell_png), Image.Resampling.BILINEAR
            )
            sheet.paste(pil, (x0 + k * cell_png, y0 + 14))
        scenes_json.append(
            {
                "index": s_idx,
                "anchor": int(anc),
                "t_sec": round(t_sec, 1),
                "strip": _strip_to_b64(imgs_scene, cell=jpeg_cell, quality=50, pad=2),
            }
        )

    payload = {
        "labels": [m.label for m in models],
        "count": len(picks),
        "metrics": metrics,
        "scenes": scenes_json,
    }
    return payload, sheet


# -- Panel B: PAPredictor VAE-Decoded Predictions -----------------------------


def _centered_spatial_tube(times: int, frac_hw: tuple[int, int] = (4, 4)) -> Tensor:
    """Deterministic centered spatial tube mask ``(1, T*64)`` bool (True hidden)."""
    gh = gw = tok_vae.PA_GRID
    mh, mw = frac_hw
    r0 = (gh - mh) // 2
    c0 = (gw - mw) // 2
    tube = torch.zeros(1, times, gh, gw, dtype=torch.bool)
    tube[:, :, r0 : r0 + mh, c0 : c0 + mw] = True
    return tube.reshape(1, -1)


@torch.no_grad()
def extract_panel_b(
    model: LoadedModel,
    eval_src: U8Reader | Tensor,
    starts: Tensor,
    keep_mask: Tensor,
    *,
    scene_count: int = 4,
    jpeg_cell: int = 60,
) -> tuple[dict[str, Any], Image.Image]:
    """Decode ``PAPredictor`` predictions across future, past, and spatial tube."""
    anchors = select_diverse_indices(keep_mask, scene_count, edge_pad=max(PANEL_B_LAGS))
    all_false = torch.zeros(
        1, model.times * tok_vae.PA_GRID * tok_vae.PA_GRID, dtype=torch.bool
    )
    all_true = torch.ones(
        1, model.times * tok_vae.PA_GRID * tok_vae.PA_GRID, dtype=torch.bool
    )
    tube_mask = _centered_spatial_tube(model.times, (4, 4))

    conditions: list[tuple[str, int, str, float]] = [
        *[
            (f"fut_{d}", d, f"+{0.8 * d:.1f}s (future)", math.log2(d) + 1.0)
            for d in PANEL_B_LAGS
        ],
        *[
            (f"past_{d}", -d, f"-{0.8 * d:.1f}s (past)", -(math.log2(d) + 1.0))
            for d in PANEL_B_LAGS
        ],
        ("spatial_tube", 0, "0.0s (50% spatial tube)", 0.0),
    ]

    rows_json: list[dict[str, Any]] = []
    # Summary accumulators per condition key
    agg: dict[str, dict[str, list[float]]] = {
        key: {"token_mse": [], "psnr": []} for key, _, _, _ in conditions
    }

    cell = 96
    row_h = cell + 26
    pad = 4
    w_png = 220 + (4 * (cell + pad)) + 16
    h_png = 44 + min(len(anchors), 2) * len(conditions) * row_h
    sheet = Image.new("RGB", (w_png, h_png), (18, 21, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (12, 12),
        f"Panel B: PAPredictor VAE Decode ({model.label}) [Input | Pred | GT | Diff x4]",
        fill=(235, 240, 248),
    )

    y_cursor = 40
    for s_idx, anc in enumerate(anchors):
        s0 = int(starts[anc])
        x_ctx = eval_src[s0 : s0 + 8][None]
        gt_ctx_vis = (x_ctx[0, 0].float() + 0.5) / 256.0
        scene_items: list[dict[str, Any]] = []
        for key, delta, title, ell_val in conditions:
            t_anc = anc + delta
            ts = int(starts[t_anc])
            x_tgt = eval_src[ts : ts + 8][None]
            if delta == 0:
                enc_hid = tube_mask
                pm = tube_mask
                inp_img = mask_overlay(gt_ctx_vis[None], enc_hid, times=model.times)[0]
            else:
                enc_hid = all_false
                pm = all_true
                inp_img = gt_ctx_vis
            res = predict_pa_g2(
                model,
                x_ctx,
                x_tgt,
                ell=torch.tensor([ell_val], dtype=torch.float64),
                enc_hidden=enc_hid,
                pred_mask=pm,
                composite=(delta == 0),
            )
            pred_img = res["pred_frames"][0, 0]
            gt_img = res["gt_frames"][0, 0]
            diff_img = _abs_diff_vis(pred_img, gt_img)
            tok_mse = float(res["token_mse"][0])
            psnr_val = float(res["psnr"][0])
            agg[key]["token_mse"].append(tok_mse)
            agg[key]["psnr"].append(psnr_val)
            strip_b64 = _strip_to_b64(
                [inp_img, pred_img, gt_img, diff_img], cell=jpeg_cell, quality=50
            )
            scene_items.append(
                {
                    "key": key,
                    "delta": delta,
                    "title": title,
                    "token_mse": round(tok_mse, 5),
                    "psnr": round(psnr_val, 2),
                    "strip": strip_b64,
                }
            )
            if s_idx < 2:
                draw.text(
                    (12, y_cursor + 18), f"S{s_idx + 1} {title}", fill=(200, 212, 228)
                )
                draw.text(
                    (12, y_cursor + 34),
                    f"MSE {tok_mse:.3f} PSNR {psnr_val:.1f}",
                    fill=(155, 172, 195),
                )
                for k, im in enumerate([inp_img, pred_img, gt_img, diff_img]):
                    pil = _tensor_to_pil(im).resize(
                        (cell, cell), Image.Resampling.BILINEAR
                    )
                    sheet.paste(pil, (220 + k * (cell + pad), y_cursor + 4))
                y_cursor += row_h
        rows_json.append(
            {
                "scene": s_idx,
                "anchor": int(anc),
                "t_sec": round(s0 * 0.1, 1),
                "items": scene_items,
            }
        )

    summary = {
        k: {
            "mean_token_mse": round(sum(v["token_mse"]) / len(v["token_mse"]), 5),
            "mean_psnr": round(sum(v["psnr"]) / len(v["psnr"]), 2),
        }
        for k, v in agg.items()
    }
    return {
        "model": model.label,
        "conditions": [k for k, _, _, _ in conditions],
        "summary": summary,
        "scenes": rows_json,
    }, sheet


# -- Panel C: +/-10.4 s Horizon (PAPredictor vs Linear vs minGRU) -------------


@dataclass
class HorizonBundle:
    wh: Whitener
    sets: dict[str, SeqSet]
    gru_conf: GRUConf
    fut_model: GRUPredictor
    past_model: GRUPredictor
    mean_train: Tensor
    curves: dict[str, Any]


@torch.no_grad()
def encode_codes_for_horizon(
    fn: Callable[[Tensor], Tensor],
    conf: Any,
    sets_dir: Path,
    *,
    hires: Path | None,
    dev: torch.device,
    gru_conf: GRUConf,
    k: int = 64,
    ws_zurich_ref_root: tuple[Any, Any, Tensor, Path] | None = None,
) -> tuple[Whitener, dict[str, SeqSet], Tensor]:
    """Whiten ``fn`` across train, val, and cut-free Zurich for +/-10.4 s lags."""
    fconf = FndConf()
    gconf = GeomConf()
    ws, zurich, ref, root = (
        sets_and_ref(
            conf,
            sets_dir,
            None,
            gconf,
            WidthConf(),
            FillConf(),
            None,
            None,
            hires=hires,
        )
        if ws_zurich_ref_root is None
        else ws_zurich_ref_root
    )
    raw_ref = torch.cat([fn(c.to(dev)).double().cpu() for c in ref.split(BATCH)])
    wh = Whitener.fit(raw_ref, k, c_eps=gconf.c_eps)
    t = conf.data.tours
    names = [v for v in videos(root) if v != t.held_out]
    roles = split_videos(names, fconf.split_seed)
    sets: dict[str, SeqSet] = {}
    for role in ("train", "val"):
        ws_, lengths = [], []
        for v in roles[role]:
            reader = fnd_dyn.same_frames(root, hires, v)
            starts = fnd_dyn.stack_starts(len(reader), t.frames, t.stride)
            ws_.append(
                fnd_dyn.encode_stacks(
                    fn,
                    lambda a, b, r=reader: r[a:b],
                    starts,
                    t.frames,
                    t.stride,
                    dev,
                    wh.white,
                    fconf.read,
                )
            )
            lengths.append(len(starts))
        sets[role] = seq_set(torch.cat(ws_), lengths, gru_conf.margin, fconf.block)
    eval_src: Tensor | U8Reader = (
        zurich.frames if hires is None else fnd_dyn.same_frames(root, hires, t.held_out)
    )
    starts = fnd_dyn.stack_starts(len(eval_src), t.frames, t.stride)
    wz = fnd_dyn.encode_stacks(
        fn,
        lambda a, b: eval_src[a:b],
        starts,
        t.frames,
        t.stride,
        dev,
        wh.white,
        fconf.read,
    )
    keep = fnd_dyn.cut_keep(
        ws.before, starts, (t.frames - 1) * t.stride, gru_conf.margin
    )
    sets["zurich"] = seq_set(wz, [len(wz)], gru_conf.margin, fconf.block, keep=keep)
    return wh, sets, starts


def fit_horizon_bundle(
    wh: Whitener,
    sets: dict[str, SeqSet],
    *,
    lags: tuple[int, ...] = HORIZON_LAGS,
    gru_conf: GRUConf | None = None,
    seed: int = 0,
    dev: torch.device,
) -> HorizonBundle:
    """Fit Ridge Linear + 2-layer ``minGRU`` in both directions over ``lags``."""
    gc = (
        GRUConf(lags=lags, layers=2)
        if gru_conf is None
        else GRUConf(
            width=gru_conf.width,
            layers=gru_conf.layers,
            window=gru_conf.window,
            burn=gru_conf.burn,
            lags=lags,
            lr=gru_conf.lr,
            weight_decay=gru_conf.weight_decay,
            batch=gru_conf.batch,
            patience=gru_conf.patience,
            max_epochs=gru_conf.max_epochs,
            chunk=gru_conf.chunk,
        )
    )
    fut_sets = sets
    past_sets = {k: v.reversed() for k, v in sets.items()}
    fut_model, fut_fit = fit_gru(fut_sets["train"], fut_sets["val"], gc, seed, dev)
    past_model, past_fit = fit_gru(past_sets["train"], past_sets["val"], gc, seed, dev)
    mean_tr = fut_sets["train"].w.double().mean(0)

    def _eval_dir(
        model: GRUPredictor, seq: SeqSet, signs: int
    ) -> list[dict[str, float]]:
        with torch.no_grad():
            pred_gru = predict_at(model, seq, gc, dev)  # (A, L, k) f64
            w_dev = seq.w.float().to(dev)
            pred_lin = model.linear(w_dev, seq.anchors.to(dev)).double().cpu()
        w = seq.w.double()
        now = w[seq.anchors]
        rows = []
        for idx, lag in enumerate(lags):
            tgt = w[seq.anchors + lag]
            e_gru = float((pred_gru[:, idx] - tgt).square().sum(1).mean())
            e_lin = float((pred_lin[:, idx] - tgt).square().sum(1).mean())
            e_copy = float((now - tgt).square().sum(1).mean())
            e_clim = float((mean_tr - tgt).square().sum(1).mean())
            rows.append(
                {
                    "delta": signs * lag,
                    "dt_sec": round(signs * lag * 0.8, 2),
                    "mse_gru": e_gru,
                    "mse_lin": e_lin,
                    "mse_copy": e_copy,
                    "mse_clim": e_clim,
                    "r_copy_gru": e_gru / max(e_copy, 1e-12),
                    "r_copy_lin": e_lin / max(e_copy, 1e-12),
                    "r_clim_gru": e_gru / max(e_clim, 1e-12),
                    "r_clim_lin": e_lin / max(e_clim, 1e-12),
                }
            )
        return rows

    past_rows = list(reversed(_eval_dir(past_model, past_sets["zurich"], -1)))
    fut_rows = _eval_dir(fut_model, fut_sets["zurich"], 1)
    return HorizonBundle(
        wh=wh,
        sets=sets,
        gru_conf=gc,
        fut_model=fut_model,
        past_model=past_model,
        mean_train=mean_tr,
        curves={
            "fut_epochs": fut_fit.epochs,
            "fut_best": fut_fit.best,
            "past_epochs": past_fit.epochs,
            "past_best": past_fit.best,
            "rows": [*past_rows, *fut_rows],
        },
    )


def _draw_curve_chart(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    xs: Sequence[float],
    series: Sequence[tuple[str, Sequence[float], tuple[int, int, int]]],
    *,
    title: str,
    y_min: float = 0.0,
    y_max: float = 1.25,
) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(24, 28, 36), outline=(55, 65, 82))
    draw.text((x0 + 8, y0 + 4), title, fill=(225, 232, 245))
    px0, py0, px1, py1 = x0 + 36, y0 + 24, x1 - 14, y1 - 24
    # Horizontal reference lines and y-axis labels
    refs = (0.5, 1.0) if y_max <= 2.0 else (y_min, 0.5 * (y_min + y_max), y_max)
    for ref_y in refs:
        if y_min <= ref_y <= y_max:
            ry = py1 - (ref_y - y_min) / (y_max - y_min) * (py1 - py0)
            draw.line([(px0, ry), (px1, ry)], fill=(65, 74, 90), width=1)
            fmt = f"{ref_y:.1f}" if y_max <= 2.0 else f"{ref_y:.0f}"
            draw.text((x0 + 6, ry - 6), fmt, fill=(140, 152, 170))
    # Vertical zero line
    xmin, xmax = min(xs), max(xs)
    if xmin < 0 < xmax:
        zx = px0 + (0.0 - xmin) / (xmax - xmin) * (px1 - px0)
        draw.line([(zx, py0), (zx, py1)], fill=(90, 98, 118), width=1)
    lx = px0
    for label, ys, col in series:
        pts = [
            (
                px0 + (x - xmin) / max(xmax - xmin, 1e-6) * (px1 - px0),
                py1
                - (max(y_min, min(y_max, y)) - y_min) / (y_max - y_min) * (py1 - py0),
            )
            for x, y in zip(xs, ys, strict=True)
        ]
        if len(pts) >= 2:
            draw.line(pts, fill=col, width=2)
        draw.text((lx, y1 - 16), label, fill=col)
        lx += len(label) * 7 + 16


@torch.no_grad()
def extract_panel_c(
    pa_model: LoadedModel,
    vae_bundle: HorizonBundle,
    pa_bundle: HorizonBundle | None,
    eval_src: U8Reader | Tensor,
    starts: Tensor,
    *,
    anchor_count: int = 3,
    jpeg_cell: int = 54,
) -> tuple[dict[str, Any], Image.Image]:
    """Extract +/-10.4 s decoded timeline strips + error curves + PC1-4 trajectories."""
    zur_seq = vae_bundle.sets["zurich"]
    past_seq = zur_seq.reversed()
    n_anchors = len(zur_seq.anchors)
    if n_anchors == 0:
        raise ValueError("no valid cut-free Zurich anchors for horizon panel")
    picks = (
        torch.linspace(0, n_anchors - 1, min(anchor_count, n_anchors))
        .round()
        .long()
        .tolist()
    )

    dev = pa_model.vae.log_sigma.device
    w_fut = zur_seq.w.float().to(dev)
    w_past = past_seq.w.float().to(dev)
    fut_preds = predict_at(vae_bundle.fut_model, zur_seq, vae_bundle.gru_conf, dev)
    past_preds = predict_at(vae_bundle.past_model, past_seq, vae_bundle.gru_conf, dev)
    lin_fut = vae_bundle.fut_model.linear(w_fut, zur_seq.anchors.to(dev)).double().cpu()
    lin_past = (
        vae_bundle.past_model.linear(w_past, past_seq.anchors.to(dev)).double().cpu()
    )
    all_false = torch.zeros(
        1,
        pa_model.times * tok_vae.PA_GRID * tok_vae.PA_GRID,
        dtype=torch.bool,
        device=dev,
    )

    deltas = list(PANEL_C_DISPLAY_DELTAS)
    lags = vae_bundle.gru_conf.lags
    lag_to_idx = {lag: idx for idx, lag in enumerate(lags)}
    scenes_json: list[dict[str, Any]] = []

    pa_horizon_tok_mse: dict[int, list[float]] = {d: [] for d in deltas if d != 0}
    pa_horizon_psnr: dict[int, list[float]] = {d: [] for d in deltas if d != 0}
    gru_horizon_psnr: dict[int, list[float]] = {d: [] for d in deltas if d != 0}
    lin_horizon_psnr: dict[int, list[float]] = {d: [] for d in deltas if d != 0}

    # Precompute PNG canvas (strips for first 2 anchors + bottom curves)
    cell = 66
    pad = 2
    strip_w = len(deltas) * (cell + pad)
    w_png = max(980, 120 + strip_w + 16)
    n_draw_scenes = min(len(picks), 2)
    h_png = 44 + n_draw_scenes * (4 * (cell + 6) + 26) + 240
    sheet = Image.new("RGB", (w_png, h_png), (18, 21, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (12, 12),
        f"Panel C: +/-10.4s Horizon Forecast ({pa_model.label}) [GT / PAPredictor / Linear / minGRU]",
        fill=(235, 240, 248),
    )

    y_cur = 38
    for s_idx, a_pos in enumerate(picks):
        anc = int(zur_seq.anchors[a_pos])
        t0 = int(starts[anc])
        x_anc = eval_src[t0 : t0 + 8][None]
        row_gt: list[Tensor] = []
        row_pa: list[Tensor] = []
        row_lin: list[Tensor] = []
        row_gru: list[Tensor] = []
        pc_gt: list[list[float]] = []
        pc_lin: list[list[float]] = []
        pc_gru: list[list[float]] = []

        # Reference frame 0 at anchor for delta=0
        anc_dec = predict_pa_g2(
            pa_model,
            x_anc,
            x_anc,
            ell=torch.tensor([0.0], dtype=torch.float64),
            enc_hidden=all_false,
            pred_mask=torch.ones_like(all_false),
        )["recon_gt_frames"][0, 0]
        w_anc = zur_seq.w[anc].float()

        for d in deltas:
            idx_target = anc + d
            ts = int(starts[idx_target])
            x_tgt = eval_src[ts : ts + 8][None]
            gt_f0 = (x_tgt[0, 0].float() + 0.5) / 256.0
            row_gt.append(gt_f0)
            w_true = zur_seq.w[idx_target].float()
            pc_gt.append([round(float(v), 3) for v in w_true[:4]])

            if d == 0:
                row_pa.append(anc_dec)
                row_lin.append(anc_dec)
                row_gru.append(anc_dec)
                pc_lin.append([round(float(v), 3) for v in w_anc[:4]])
                pc_gru.append([round(float(v), 3) for v in w_anc[:4]])
                continue

            # PAPredictor (trained up to |d|<=8, extrapolated for |d|>8)
            ell_val = (1 if d > 0 else -1) * (math.log2(abs(d)) + 1.0)
            res_pa = predict_pa_g2(
                pa_model,
                x_anc,
                x_tgt,
                ell=torch.tensor([ell_val], dtype=torch.float64),
                enc_hidden=all_false,
                pred_mask=torch.ones_like(all_false),
            )
            pa_f0 = res_pa["pred_frames"][0, 0]
            row_pa.append(pa_f0)
            pa_horizon_tok_mse[d].append(float(res_pa["token_mse"][0]))
            pa_horizon_psnr[d].append(float(res_pa["psnr"][0]))

            # Linear + minGRU whitened prediction -> Whitener inverse -> unmerge + VAE decode
            li = lag_to_idx[abs(d)]
            w_l = (lin_fut[a_pos, li] if d > 0 else lin_past[a_pos, li]).float()
            w_g = (fut_preds[a_pos, li] if d > 0 else past_preds[a_pos, li]).float()
            pc_lin.append([round(float(v), 3) for v in w_l[:4]])
            pc_gru.append([round(float(v), 3) for v in w_g[:4]])

            z_lg = whiten_invert(vae_bundle.wh, torch.stack([w_l, w_g])).reshape(
                2, 256, 32
            )
            dec_lg = decode_tokens(
                pa_model.vae,
                z_lg.to(dev),
                grid=pa_model.grid,
                pullback=pa_model.pullback,
            ).cpu()
            row_lin.append(dec_lg[0, 0])
            row_gru.append(dec_lg[1, 0])
            lin_horizon_psnr[d].append(
                float(psnr_per_sample(dec_lg[0:1], (x_tgt.float() + 0.5) / 256.0)[0])
            )
            gru_horizon_psnr[d].append(
                float(psnr_per_sample(dec_lg[1:2], (x_tgt.float() + 0.5) / 256.0)[0])
            )

        if s_idx < n_draw_scenes:
            draw.text(
                (12, y_cur),
                f"Anchor #{s_idx + 1} (t={t0 * 0.1:.1f}s)",
                fill=(195, 210, 230),
            )
            for idx_col, d in enumerate(deltas):
                cx = 112 + idx_col * (cell + pad)
                col_t = (255, 200, 110) if abs(d) > 8 else (190, 210, 235)
                draw.text((cx + 8, y_cur + 11), f"{0.8 * d:+.1f}s", fill=col_t)
            y_row = y_cur + 24
            for r_lbl, frames_row in (
                ("GT", row_gt),
                ("PAPred", row_pa),
                ("Linear", row_lin),
                ("minGRU", row_gru),
            ):
                draw.text((16, y_row + 22), r_lbl, fill=(210, 220, 235))
                for idx_col, fr in enumerate(frames_row):
                    pil = _tensor_to_pil(fr).resize(
                        (cell, cell), Image.Resampling.BILINEAR
                    )
                    sheet.paste(pil, (112 + idx_col * (cell + pad), y_row))
                y_row += cell + 4
            y_cur = y_row + 8

        scenes_json.append(
            {
                "scene": s_idx,
                "anchor": anc,
                "t_sec": round(t0 * 0.1, 1),
                "gt_strip": _strip_to_b64(row_gt, cell=jpeg_cell, quality=48, pad=2),
                "pa_strip": _strip_to_b64(row_pa, cell=jpeg_cell, quality=48, pad=2),
                "lin_strip": _strip_to_b64(row_lin, cell=jpeg_cell, quality=48, pad=2),
                "gru_strip": _strip_to_b64(row_gru, cell=jpeg_cell, quality=48, pad=2),
                "pc_gt": pc_gt,
                "pc_lin": pc_lin,
                "pc_gru": pc_gru,
            }
        )

    vae_rows = vae_bundle.curves["rows"]
    dts = [r["dt_sec"] for r in vae_rows]
    chart_series = [
        ("VAE minGRU", [r["r_copy_gru"] for r in vae_rows], (90, 200, 250)),
        ("VAE Linear", [r["r_copy_lin"] for r in vae_rows], (180, 190, 205)),
    ]
    if pa_bundle is not None:
        pa_rows = pa_bundle.curves["rows"]
        chart_series.append(
            (
                f"{pa_model.label} minGRU",
                [r["r_copy_gru"] for r in pa_rows],
                (110, 235, 160),
            )
        )
    _draw_curve_chart(
        draw,
        (16, y_cur + 6, w_png // 2 - 10, h_png - 12),
        dts,
        chart_series,
        title="R_copy across [-10.4s, +10.4s] (Zurich)",
    )
    _draw_curve_chart(
        draw,
        (w_png // 2 + 10, y_cur + 6, w_png - 16, h_png - 12),
        [0.8 * d for d in deltas if d != 0],
        [
            (
                "PAPred PSNR",
                [
                    sum(pa_horizon_psnr[d]) / len(pa_horizon_psnr[d])
                    for d in deltas
                    if d != 0
                ],
                (250, 180, 95),
            ),
            (
                "minGRU PSNR",
                [
                    sum(gru_horizon_psnr[d]) / len(gru_horizon_psnr[d])
                    for d in deltas
                    if d != 0
                ],
                (90, 200, 250),
            ),
            (
                "Linear PSNR",
                [
                    sum(lin_horizon_psnr[d]) / len(lin_horizon_psnr[d])
                    for d in deltas
                    if d != 0
                ],
                (180, 190, 205),
            ),
        ],
        title="Decoded Pixel PSNR (dB) vs Delta t",
        y_min=10.0,
        y_max=28.0,
    )

    payload = {
        "deltas": deltas,
        "dt_secs": [round(0.8 * d, 2) for d in deltas],
        "vae_curves": vae_bundle.curves,
        "pa_curves": None if pa_bundle is None else pa_bundle.curves,
        "decoded_psnr": {
            "deltas": [d for d in deltas if d != 0],
            "pa": [
                round(sum(pa_horizon_psnr[d]) / len(pa_horizon_psnr[d]), 2)
                for d in deltas
                if d != 0
            ],
            "gru": [
                round(sum(gru_horizon_psnr[d]) / len(gru_horizon_psnr[d]), 2)
                for d in deltas
                if d != 0
            ],
            "lin": [
                round(sum(lin_horizon_psnr[d]) / len(lin_horizon_psnr[d]), 2)
                for d in deltas
                if d != 0
            ],
            "pa_token_mse": [
                round(sum(pa_horizon_tok_mse[d]) / len(pa_horizon_tok_mse[d]), 5)
                for d in deltas
                if d != 0
            ],
        },
        "scenes": scenes_json,
    }
    return payload, sheet


# -- Panel D: Pillar 3 Spatial Half-Screen Completion -------------------------


@torch.no_grad()
def extract_panel_d(
    model: LoadedModel,
    eval_src: U8Reader | Tensor,
    starts: Tensor,
    keep_mask: Tensor,
    *,
    scene_count: int = 4,
    jpeg_cell: int = 62,
) -> tuple[dict[str, Any], Image.Image]:
    """Decode zero-leakage half-screen completion (left->right, top->bottom)."""
    picks = select_diverse_indices(keep_mask, scene_count)
    half_specs = (("left", "left -> right"), ("top", "top -> bottom"))
    rows_json: list[dict[str, Any]] = []

    cell = 96
    pad = 4
    w_png = 200 + 4 * (cell + pad) + 16
    h_png = 44 + len(picks) * len(half_specs) * (cell + 14)
    sheet = Image.new("RGB", (w_png, h_png), (18, 21, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (12, 12),
        f"Panel D: Pillar 3 Half-Screen Completion ({model.label}) [Masked | Completed | GT | Diff x4]",
        fill=(235, 240, 248),
    )

    y_cur = 38
    psnr_by_half: dict[str, list[float]] = {h: [] for h, _ in half_specs}
    tok_by_half: dict[str, list[float]] = {h: [] for h, _ in half_specs}
    for s_idx, anc in enumerate(picks):
        s0 = int(starts[anc])
        x = eval_src[s0 : s0 + 8][None]
        gt_f0 = (x[0, 0].float() + 0.5) / 256.0
        for half, title in half_specs:
            # half_keep returns True on the kept visible half -> hide opposite half.
            hid = (
                ~half_keep(half, (model.times, tok_vae.PA_GRID, tok_vae.PA_GRID))
            ).reshape(1, -1)
            res = predict_pa_g2(
                model,
                x,
                x,
                ell=torch.tensor([0.0], dtype=torch.float64),
                enc_hidden=hid,
                pred_mask=hid,
                composite=True,
            )
            masked_in = mask_overlay(gt_f0[None], hid, times=model.times)[0]
            comp_img = res["pred_frames"][0, 0]
            gt_img = res["gt_frames"][0, 0]
            diff_img = _abs_diff_vis(comp_img, gt_img)
            t_mse = float(res["token_mse"][0])
            psnr_v = float(res["psnr"][0])
            tok_by_half[half].append(t_mse)
            psnr_by_half[half].append(psnr_v)
            rows_json.append(
                {
                    "scene": s_idx,
                    "anchor": int(anc),
                    "t_sec": round(s0 * 0.1, 1),
                    "half": half,
                    "title": title,
                    "token_mse": round(t_mse, 5),
                    "psnr": round(psnr_v, 2),
                    "strip": _strip_to_b64(
                        [masked_in, comp_img, gt_img, diff_img],
                        cell=jpeg_cell,
                        quality=52,
                    ),
                }
            )
            draw.text((12, y_cur + 20), f"S{s_idx + 1} {title}", fill=(200, 212, 228))
            draw.text(
                (12, y_cur + 36),
                f"MSE {t_mse:.3f} PSNR {psnr_v:.1f}",
                fill=(155, 172, 195),
            )
            for k, im in enumerate([masked_in, comp_img, gt_img, diff_img]):
                pil = _tensor_to_pil(im).resize((cell, cell), Image.Resampling.BILINEAR)
                sheet.paste(pil, (200 + k * (cell + pad), y_cur + 4))
            y_cur += cell + 14

    summary = {
        h: {
            "mean_token_mse": round(sum(tok_by_half[h]) / len(tok_by_half[h]), 5),
            "mean_psnr": round(sum(psnr_by_half[h]) / len(psnr_by_half[h]), 2),
        }
        for h, _ in half_specs
    }
    return {"model": model.label, "summary": summary, "rows": rows_json}, sheet


# -- CLI ----------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m exp.vision.viz_vae_pa")
    ap.add_argument("--ckpt", type=Path, required=True, help="flagship PA checkpoint")
    ap.add_argument("--label", default="t8c8 (flagship)", help="label of flagship")
    ap.add_argument(
        "--alt-ckpt", type=Path, help="comparison PA checkpoint (e.g. t16c32)"
    )
    ap.add_argument("--alt-label", default="t16c32", help="label of comparison")
    ap.add_argument(
        "--extra-ckpt", type=Path, help="optional 3rd checkpoint (e.g. v2s4)"
    )
    ap.add_argument("--extra-label", default="v2s4-pc-mt-bf16", help="label of 3rd")
    ap.add_argument("--conf", type=Path, default=Path(CONF_DEFAULT))
    ap.add_argument("--sets", type=Path, default=Path(SETS_DEFAULT))
    ap.add_argument("--hires-data", default=DATA_VERSION_DEFAULT)
    ap.add_argument("--hires-root", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    configure_determinism(a.device)
    dev = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)

    # Load conf via EvalConf / compose compatible helper
    from exp.vision.geom_eval import _conf_of

    conf = _conf_of(a.conf, a.device)
    hires = a.hires_root or tours_root(a.hires_data)
    gconf = GeomConf()
    ws, zurich, ref, root = sets_and_ref(
        conf, a.sets, None, gconf, WidthConf(), FillConf(), None, None, hires=hires
    )

    models = [load_model(a.ckpt, a.label, a.device)]
    if a.alt_ckpt is not None:
        models.append(load_model(a.alt_ckpt, a.alt_label, a.device))
    if a.extra_ckpt is not None:
        models.append(load_model(a.extra_ckpt, a.extra_label, a.device))

    eval_src = fnd_dyn.same_frames(root, hires, conf.data.tours.held_out)
    starts = fnd_dyn.stack_starts(
        len(eval_src), conf.data.tours.frames, conf.data.tours.stride
    )
    keep_all = fnd_dyn.cut_keep(
        ws.before, starts, (conf.data.tours.frames - 1) * conf.data.tours.stride, 0
    )

    panel_a, img_a = extract_panel_a(models, eval_src, starts, keep_all, count=24)
    img_a.save(a.out / "panel_a_recon24.png")

    flagship = models[0]
    keep_b = fnd_dyn.cut_keep(
        ws.before,
        starts,
        (conf.data.tours.frames - 1) * conf.data.tours.stride,
        max(PANEL_B_LAGS),
    )
    panel_b, img_b = extract_panel_b(flagship, eval_src, starts, keep_b)
    img_b.save(a.out / "panel_b_pred.png")

    gc = GRUConf(lags=HORIZON_LAGS, layers=2)
    wh_vae, sets_vae, starts_c = encode_codes_for_horizon(
        pa.vae_fn(str(a.ckpt), a.device),
        conf,
        a.sets,
        hires=hires,
        dev=dev,
        gru_conf=gc,
        ws_zurich_ref_root=(ws, zurich, ref, root),
    )
    bundle_vae = fit_horizon_bundle(wh_vae, sets_vae, gru_conf=gc, seed=0, dev=dev)

    pa_raw_fn = pa.h_fn(str(a.ckpt), a.device)
    pa_pca_gen = torch.Generator().manual_seed(conf.seed + PCA_SEED)
    pa_fn = PCACode.fit(
        pa_raw_fn, ref, gconf.pca_dim, gen=pa_pca_gen, device=a.device
    ).mu
    wh_pa, sets_pa, _ = encode_codes_for_horizon(
        pa_fn,
        conf,
        a.sets,
        hires=hires,
        dev=dev,
        gru_conf=gc,
        ws_zurich_ref_root=(ws, zurich, ref, root),
    )
    bundle_pa = fit_horizon_bundle(wh_pa, sets_pa, gru_conf=gc, seed=0, dev=dev)

    panel_c, img_c = extract_panel_c(
        flagship, bundle_vae, bundle_pa, eval_src, starts_c
    )
    img_c.save(a.out / "panel_c_horizon.png")

    panel_d, img_d = extract_panel_d(flagship, eval_src, starts, keep_all)
    img_d.save(a.out / "panel_d_spatial.png")

    summary: dict[str, Any] = {
        "ckpt": str(a.ckpt),
        "alt_ckpt": None if a.alt_ckpt is None else str(a.alt_ckpt),
        "extra_ckpt": None if a.extra_ckpt is None else str(a.extra_ckpt),
        "panel_a": panel_a,
        "panel_b": panel_b,
        "panel_c": panel_c,
        "panel_d": panel_d,
    }
    if a.extra_ckpt is not None:
        extra_m = models[-1]
        pb_ex, img_b_ex = extract_panel_b(extra_m, eval_src, starts, keep_b)
        img_b_ex.save(a.out / "panel_b_extra.png")
        pd_ex, img_d_ex = extract_panel_d(extra_m, eval_src, starts, keep_all)
        img_d_ex.save(a.out / "panel_d_extra.png")
        summary["panel_b_extra"] = pb_ex
        summary["panel_d_extra"] = pd_ex

    out_json = a.out / "viz_summary.json"
    out_json.write_text(json.dumps(summary, indent=1))
    return out_json


if __name__ == "__main__":
    main()
