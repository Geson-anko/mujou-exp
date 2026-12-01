"""Unit and synthetic oracle tests for ``exp.vision.viz_vae_pa``."""

import math

import torch
from PIL import Image

from exp.lib.gru_dyn import GRUConf, seq_set
from exp.lib.midpoint import Whitener
from exp.vision import pa, tok_vae, viz_vae_pa
from exp.vision.compose import from_dict
from exp.vision.fnd_guard import half_keep
from tests.vision.test_pa import small_conf
from tests.vision.test_tok_vae import WIDTH


def _make_loaded(
    label: str, shape_name: str, *, seed: int = 0
) -> viz_vae_pa.LoadedModel:
    conf = from_dict(small_conf())
    shape = tok_vae.SHAPES[shape_name]
    vae = tok_vae.build(shape, seed=seed, device="cpu", width=WIDTH).eval()
    mods = pa.build(
        conf,
        seed=seed + 1,
        pred_width=64,
        pred_blocks=1,
        norm="hybrid",
        enc_width=128,
        enc_blocks=2,
        enc_mask_token=True,
    )
    for m in mods.modules().values():
        m.eval()
    return viz_vae_pa.LoadedModel(
        label=label,
        conf=conf,
        settings={"times": 4, "norm": "hybrid", "enc_mask_token": True},
        vae=vae,
        mods=mods,
        pullback=False,
        grid=pa.SIZE // shape.patch,
        times=4,
        heads=conf.model.head_count,
        causal=False,
        final_ln=True,
    )


def _moving_video(n_stacks: int, seed: int = 0) -> torch.Tensor:
    """Create smooth synthetic ``(8 * n_stacks, 3, 128, 128)`` uint8 video."""
    n_f = 8 * n_stacks
    t = torch.linspace(0.0, 4.0 * math.pi, n_f)[:, None, None]
    y = torch.linspace(-1.0, 1.0, 128)[None, :, None]
    x = torch.linspace(-1.0, 1.0, 128)[None, None, :]
    r = 0.5 + 0.45 * torch.sin(2.5 * x + t + 0.1 * seed) * torch.cos(1.8 * y)
    g = 0.5 + 0.45 * torch.cos(2.0 * y - 0.7 * t) * torch.sin(1.3 * x)
    b = 0.5 + 0.4 * torch.sin(1.5 * (x + y) + 0.5 * t)
    vid = torch.stack([r, g, b], dim=1).clamp(0.0, 1.0)
    return (vid * 255.0).round().to(torch.uint8)


class TestVizVaePa:
    def test_whiten_invert_and_decode_round_trip(self):
        gen = torch.Generator().manual_seed(7)
        ref = torch.randn(40, 24, generator=gen)
        wh = Whitener.fit(ref, 24, c_eps=0.0)
        z = torch.randn(5, 24, generator=gen)
        w = wh.white(z)
        z_back = viz_vae_pa.whiten_invert(wh, w)
        torch.testing.assert_close(z_back, z, rtol=1e-4, atol=1e-4)

        m = _make_loaded("t8c8", "t8c8")
        tokens = torch.randn(2, 256, 32, generator=gen)
        frames = viz_vae_pa.decode_tokens(m.vae, tokens, grid=m.grid)
        assert frames.shape == (2, 8, 3, 128, 128)
        assert frames.min() >= 0.0 and frames.max() <= 1.0

    def test_predict_pa_g2_zero_opposite_half_leakage(self):
        m = _make_loaded("t8c8", "t8c8")
        vid = _moving_video(2)
        x = vid[:8][None]
        alt = _moving_video(2, seed=99)[:8][None]
        hid = (~half_keep("left", (4, 8, 8))).reshape(1, -1)
        x_pert = x.clone()
        # Perturb right half [:, :, :, :, 64:] arbitrarily -> must not move left->right prediction.
        x_pert[:, :, :, :, 64:] = alt[:, :, :, :, 64:]

        ell = torch.tensor([0.0], dtype=torch.float64)
        out0 = viz_vae_pa.predict_pa_g2(m, x, x, ell=ell, enc_hidden=hid, pred_mask=hid)
        out1 = viz_vae_pa.predict_pa_g2(
            m, x_pert, x, ell=ell, enc_hidden=hid, pred_mask=hid
        )
        assert torch.equal(out0["pred_tokens"], out1["pred_tokens"])
        assert torch.equal(out0["pred_frames"], out1["pred_frames"])
        assert torch.isfinite(out0["psnr"]).all()

        # Centered (4, 4) spatial tube mask_overlay must ONLY modify [32:96, 32:96].
        tube = viz_vae_pa._centered_spatial_tube(4, (4, 4))
        img_f0 = (x[0, 0:1].float() + 0.5) / 256.0
        overlaid = viz_vae_pa.mask_overlay(img_f0, tube, times=4)
        assert torch.equal(overlaid[:, :, :32, :], img_f0[:, :, :32, :])
        assert torch.equal(overlaid[:, :, 96:, :], img_f0[:, :, 96:, :])
        assert torch.equal(overlaid[:, :, :, :32], img_f0[:, :, :, :32])
        assert torch.equal(overlaid[:, :, :, 96:], img_f0[:, :, :, 96:])
        assert not torch.equal(overlaid[:, :, 32:96, 32:96], img_f0[:, :, 32:96, 32:96])

    def test_horizon_bundle_past_reversal_and_all_panels_smoke(self, tmp_path):
        m_t8 = _make_loaded("t8c8", "t8c8", seed=1)
        m_t16 = _make_loaded("t16c32", "t16c32", seed=2)
        n_stacks = 80
        vid = _moving_video(n_stacks)
        starts = torch.arange(0, len(vid), 8)
        keep = torch.ones(len(starts), dtype=torch.bool)

        # Panel A (24 scenes) & Panel B (future/past/spatial) & Panel D (half-screen)
        pa_a, img_a = viz_vae_pa.extract_panel_a(
            [m_t8, m_t16], vid, starts, keep, count=24
        )
        assert pa_a["count"] == 24
        assert len(pa_a["scenes"]) == 24
        assert all(
            s["strip"].startswith("data:image/jpeg;base64,") for s in pa_a["scenes"]
        )
        img_a.save(tmp_path / "a.png")
        assert Image.open(tmp_path / "a.png").size == img_a.size

        pa_b, img_b = viz_vae_pa.extract_panel_b(m_t8, vid, starts, keep, scene_count=2)
        assert len(pa_b["conditions"]) == 9
        assert all(math.isfinite(v["mean_psnr"]) for v in pa_b["summary"].values())
        img_b.save(tmp_path / "b.png")

        pa_d, img_d = viz_vae_pa.extract_panel_d(m_t8, vid, starts, keep, scene_count=2)
        assert len(pa_d["rows"]) == 4
        assert set(pa_d["summary"]) == {"left", "top"}
        img_d.save(tmp_path / "d.png")

        # Panel C on synthetic smooth sequence encoded with m_t8's VAE tokens
        stacks = vid.reshape(n_stacks, 8, 3, 128, 128)
        with torch.no_grad():
            raw = torch.cat(
                [tok_vae.tokens(m_t8.vae, c) for c in stacks.split(16)]
            ).flatten(1)
        wh = Whitener.fit(raw, 64, c_eps=1e-4)
        w = wh.white(raw).float()
        gc = GRUConf(
            width=32,
            layers=2,
            window=16,
            burn=4,
            lags=viz_vae_pa.HORIZON_LAGS,
            max_epochs=2,
        )
        seq = seq_set(w, [len(w)], gc.margin, block=40)
        past_seq = seq.reversed()
        # Verify exact past anchor equivalence: past_seq.w[p_anc + lag] == seq.w[f_anc - lag].
        for lag in (1, 5, 13):
            assert torch.allclose(
                past_seq.w[past_seq.anchors + lag], seq.w[seq.anchors - lag]
            )

        bundle = viz_vae_pa.fit_horizon_bundle(
            wh,
            {"train": seq, "val": seq, "zurich": seq},
            lags=viz_vae_pa.HORIZON_LAGS,
            gru_conf=gc,
            seed=0,
            dev=torch.device("cpu"),
        )
        assert len(bundle.curves["rows"]) == 26  # -13..-1 and +1..+13
        pa_c, img_c = viz_vae_pa.extract_panel_c(
            m_t8, bundle, bundle, vid, starts, anchor_count=2
        )
        assert pa_c["deltas"] == list(viz_vae_pa.PANEL_C_DISPLAY_DELTAS)
        assert len(pa_c["scenes"]) == 2
        for sc in pa_c["scenes"]:
            assert sc["gt_strip"].startswith("data:image/jpeg;base64,")
            assert sc["gru_strip"].startswith("data:image/jpeg;base64,")
            assert len(sc["pc_gt"]) == 13 and len(sc["pc_gru"]) == 13
        img_c.save(tmp_path / "c.png")
