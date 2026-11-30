r"""``exp.vision.fnd_guard``: the tubelets, ``time_r2``, the half view and
the linear content.

The oracles: a stack whose pixels are their frame's number and their
column's gives each tubelet its frames and its position; the tokens a
half keeps are the pixels of that half; ``time_r2`` is 1 of tokens
constant along time (with an offset per time) and $1/T$ of tokens
independent over time ($\pm$ 5 of its standard error, $\frac1T
\sqrt{2(T-1)/(T n)}$ roughly, taken as $\sqrt{2/n}/T$); the half view of an
AR(1) field over the 4 times has the closed form of its Schur complement in
the whitened coordinates ($R = \mathrm{tr}(\Sigma_h^{-1} S) /
\mathrm{tr}(\Sigma_h^{-1} D)$, $D$ the denominator's covariance), within 4
standard errors of the blocks, and a constant added to one half moves no
sum; the readout of a code that holds a part $u$ of the observation $y =
[u; v]$ has $E^{\mathrm{lin}} = \mathrm{tr}\,\Sigma_u / \mathrm{tr}\,
\Sigma_y$ and, of AR(1) parts of $r_u$, $r_v$, $E^{d,\mathrm{lin}} =
\frac{(1 - r_u)\,\mathrm{tr}\,\Sigma_u}{(1 - r_u)\,\mathrm{tr}\,\Sigma_u +
(1 - r_v)\,\mathrm{tr}\,\Sigma_v}$, within 4 standard errors of the
blocks. The JEPA's adapters: ``jepa_tokens`` are the checkpoint's tokens
(``FndCode.tokens``) and its ``time_r2`` is ``fnd_jepa.time_r2``'s; a half's
code of ``jepa_halves`` does not move, to the bit, when the pixels outside
the half change, and moves when those inside change.
"""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from torch.nn import functional as F

from exp.lib import ckpt
from exp.lib.synth_series import ou, white
from exp.lib.tours.walking_tours import videos
from exp.lib.video_io import U8Reader
from exp.vision import fnd_guard, pa, tok_vae, width_eval
from exp.vision.compose import from_dict, to_dict
from exp.vision.fnd_guard import (
    HALVES,
    PAIRS,
    ContentSet,
    HalfSets,
    _pca_half_fn,
    content_sums,
    fidelity_of,
    half_keep,
    half_rows,
    half_sets,
    jepa_halves,
    jepa_tokens,
    main,
    noninferior,
    pixel_halves,
    time_r2,
    time_r2_threshold,
    tubelets,
)
from exp.vision.fnd_jepa import (
    TOKEN_DIM,
    FndCode,
    build_fnd,
    load_fnd,
    time_r2 as jepa_time_r2,
)
from exp.vision.geom_eval import _sets_at
from exp.vision.jepa import PRED_BLOCKS, PRED_WIDTH
from exp.vision.schema.model import HEAD_DIM
from tests.vision.test_fill_eval import TINY as FILL_TINY
from tests.vision.test_fnd_jepa import FRAMES, GRID, SIZE, TIMES, conf_of, stacks
from tests.vision.test_geom_eval import TINY, tours_with_zurich
from tests.vision.test_hi128 import enlarged, write_data
from tests.vision.test_jepa_eval import SPAN, conf_of as jepa_conf_of
from tests.vision.test_pa import _outside_128, small_conf
from tests.vision.test_stream_eval import EVERY
from tests.vision.test_tok_vae import WIDTH, stacks as stacks_u8
from tests.vision.test_width_eval import WTINY

_F64 = torch.float64


def _stack() -> torch.Tensor:
    """``(1, 8, 3, 64, 64)`` u8: channel 0 the frame, 1 the column // 8,
    2 the row // 8."""
    x = torch.zeros(1, 8, 3, 64, 64, dtype=torch.uint8)
    x[0, :, 0] = torch.arange(8, dtype=torch.uint8)[:, None, None]
    x[0, :, 1] = (torch.arange(64) // 8).to(torch.uint8)[None, None, :]
    x[0, :, 2] = (torch.arange(64) // 8).to(torch.uint8)[None, :, None]
    return x


class TestTubelets:
    def test_each_token_is_its_frames_and_position(self):
        tok = tubelets(_stack()) * 255  # (1, 4, 64, 384): (f, c, py, px)
        assert tok.shape == (1, 4, 64, 384)
        box = tok[0].reshape(4, 64, 2, 3, 8, 8)
        for j in range(4):
            for p in (0, 9, 63):
                assert box[j, p, :, 0].flatten(1).unique(dim=1).flatten().tolist() == [
                    2 * j,
                    2 * j + 1,
                ]
                assert box[j, p, :, 1].unique().tolist() == [p % 8]
                assert box[j, p, :, 2].unique().tolist() == [p // 8]

    @pytest.mark.parametrize(
        "half", ["left", "right", "top", "bottom", "early", "late"]
    )
    def test_a_half_keeps_its_pixels(self, half):
        """The tubelets of the kept tokens hold the half's pixels, the same
        multiset of values."""
        x = torch.randint(0, 256, (2, 8, 3, 64, 64), dtype=torch.uint8,
                          generator=torch.Generator().manual_seed(0))  # fmt: skip
        keep = half_keep(half).flatten(0)  # (4 * 64,)
        tok = tubelets(x).flatten(1, 2)[:, keep]  # (2, 128, 384)
        pix = pixel_halves(x, half)
        assert keep.sum() == 128
        assert torch.equal(tok.flatten(1).sort(1).values, pix.sort(1).values)

    def test_an_unknown_half(self):
        with pytest.raises(ValueError, match="no half"):
            half_keep("middle")


class TestTimeR2:
    def test_constant_along_time_is_one(self):
        g = torch.Generator().manual_seed(1)
        sigma = torch.randn(500, 1, 6, 3, generator=g)
        offset = torch.randn(1, 4, 6, 3, generator=g)
        assert time_r2(sigma.expand(-1, 4, -1, -1) + offset) == pytest.approx(
            1.0, abs=1e-12
        )

    def test_independent_over_time_is_one_over_t(self):
        n, t, p, d = 4000, 4, 4, 4
        tok = torch.randn(n, t, p, d, generator=torch.Generator().manual_seed(2))
        se = math.sqrt(2 / (n * p * d)) / t
        assert time_r2(tok) == pytest.approx(1 / t, abs=5 * se)

    def test_the_threshold(self):
        assert time_r2_threshold(0.3, 0.41) == pytest.approx(0.46)


def _ar_field(
    n: int, r: float, p: int, gen: torch.Generator
) -> dict[str, torch.Tensor]:
    """The halves of tokens AR(1) over 4 times (each of ``p`` positions
    apart): ``early`` $[a_1, a_2]$, ``late`` $[a_3, a_4]$, ``(n, 2p)``."""
    a = [white(n, p, gen)]
    for _ in range(3):
        a.append(r * a[-1] + math.sqrt(1 - r * r) * white(n, p, gen))
    return {"early": torch.cat(a[:2], 1), "late": torch.cat(a[2:], 1)}


class TestHalfView:
    r = 0.6

    def _sets(self, shift: float = 0.0) -> HalfSets:
        g = torch.Generator().manual_seed(3)
        codes = {s: _ar_field(n, self.r, 2, g)
                 for s, n in (("ref", 400_000), ("train", 50_000), ("val", 10_000), ("eval", 50_000))}  # fmt: skip
        for s in codes:
            codes[s]["late"] = codes[s]["late"] + shift
        n = 50_000
        return HalfSets(codes, torch.arange(n) // 500, n // 500)

    def test_the_future_of_an_ar1_field(self):
        """Per position $\\Sigma_h = [[1, r], [r, 1]]$, the Schur complement
        $S = [[1 - r^2, r(1 - r^2)], [r(1 - r^2), 1 - r^4]]$, the copy's
        $(1 - r^2)[[2, r], [r, 2]]$, the mean's $\\Sigma_h$."""
        r = self.r
        sig = torch.tensor([[1, r], [r, 1]], dtype=_F64)
        s = torch.tensor(
            [[1 - r**2, r * (1 - r**2)], [r * (1 - r**2), 1 - r**4]], dtype=_F64
        )
        copy = (1 - r**2) * torch.tensor([[2, r], [r, 2]], dtype=_F64)
        inv = torch.linalg.inv(sig)
        want = {"copy": float((inv @ s).trace() / (inv @ copy).trace()),
                "clim": float((inv @ s).trace() / 2)}  # fmt: skip
        # the whitening weighs the error: not the raw 1 - (r^2 + r^4) / 2
        assert abs(want["clim"] - (1 - (r**2 + r**4) / 2)) > 0.05
        (row,) = half_rows(self._sets(), PAIRS["future"], k=4)
        num = torch.tensor(row["num_b"])
        for d in ("copy", "clim"):
            den = torch.tensor(row[f"{d}_b"])
            per = num / den
            se = float(per.std() / math.sqrt(len(per)))
            got = float(num.sum() / den.sum())
            assert got == pytest.approx(want[d], abs=4 * se + 4 / 50_000), (
                d,
                got,
                want[d],
            )

    def test_raw_coordinates_by_hand(self):
        """The raw form of the proposal: $1 - (r^2 + r^4)/2$, $(2 + r^2)/4$."""
        r = self.r
        s = 1 - r**2 + 1 - r**4
        assert s / 2 == pytest.approx(1 - (r**2 + r**4) / 2)
        assert s / (4 * (1 - r**2)) == pytest.approx((2 + r**2) / 4)

    def test_a_constant_on_one_half_moves_no_sum(self):
        (a,) = half_rows(self._sets(), PAIRS["past"], k=4)
        (b,) = half_rows(self._sets(shift=3.0), PAIRS["past"], k=4)
        for key in ("num_b", "copy_b", "clim_b"):
            torch.testing.assert_close(
                torch.tensor(a[key]), torch.tensor(b[key]), rtol=1e-6, atol=1e-6
            )
        assert a["scale"] == b["scale"]


class TestContent:
    ru, rv = 0.9, 0.3

    def _set(self, n: int, seed: int, blocks: bool) -> ContentSet:
        g = torch.Generator().manual_seed(seed)
        u = ou(n, 2, self.ru, g)
        v = ou(n, 3, self.rv, g)
        b = torch.arange(n) // 1000 if blocks else None
        return ContentSet(u.float(), torch.cat([u, v], 1).float(), torch.tensor([0, n]),
                          b, n // 1000 if blocks else 0)  # fmt: skip

    def test_a_code_of_a_part(self):
        row = content_sums(self._set(40_000, 1, False), self._set(5_000, 2, False),
                           self._set(40_000, 3, True))  # fmt: skip
        e, ed = fidelity_of(row)
        want_e = 2 / 5
        du, dv = 2 * (1 - self.ru) * 2, 2 * (1 - self.rv) * 3
        want_ed = du / (du + dv)
        for got, want, num, den in (
            (e, want_e, "err_b", "den_b"),
            (ed, want_ed, "derr_b", "dden_b"),
        ):
            per = 1 - torch.tensor(row[num]) / torch.tensor(row[den])
            se = float(per.std() / math.sqrt(len(per)))
            assert got == pytest.approx(want, abs=4 * se + 1e-3), (got, want)

    def test_the_evaluation_needs_blocks(self):
        s = self._set(100, 1, False)
        with pytest.raises(ValueError, match="blocks"):
            content_sums(s, s, s)

    @pytest.mark.parametrize(("e", "refs", "ok"),
                             [(0.5, [0.5, 0.6], True), (0.46, [0.5, 0.6], True),
                              (0.44, [0.5, 0.6], False)])  # fmt: skip
    def test_noninferiority_of_the_error(self, e, refs, ok):
        """$1 - E \\le 1.10 \\max(1 - E_{\\mathrm{ref}})$: 0.56 <= 0.55 fails."""
        assert noninferior(e, refs) == ok


# -- the JEPA's adapters --------------------------------------------------------


@pytest.fixture
def checkpoint(tmp_path):
    """A small JEPA's checkpoint (4 times x 4 x 4 positions), its weights
    moved off their initial values."""
    conf = conf_of(seed=4)
    mods = build_fnd(conf, seed=4)
    with torch.no_grad():
        for p in mods.parameters():
            p.add_(0.01 * torch.randn_like(p))
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.yaml").write_text(
        yaml.safe_dump(to_dict(replace(conf, device="cpu")))
    )
    settings = {
        "token_dim": TOKEN_DIM,
        "tubelet": 2,
        "predictor": {"width": PRED_WIDTH, "blocks": PRED_BLOCKS},
    }
    (run / "jepa.json").write_text(json.dumps(settings))
    path = ckpt.save_eval(run, program="fnd", group="iid", t=12.8, frame=128,
                          modules=mods.modules())  # fmt: skip
    return str(path)


def _outside(half: str) -> torch.Tensor:
    """The pixels ``(FRAMES, 3, SIZE, SIZE)`` outside ``half``."""
    m = torch.ones(FRAMES, 3, SIZE, SIZE, dtype=torch.bool)
    h = SIZE // 2
    inside = {"left": (..., slice(0, h)), "right": (..., slice(h, None)),
              "top": (..., slice(0, h), slice(None)), "bottom": (..., slice(h, None), slice(None)),
              "early": (slice(0, FRAMES // 2),), "late": (slice(FRAMES // 2, None),)}  # fmt: skip
    m[inside[half]] = False
    return m


class TestJepaCodes:
    def test_the_tokens_and_their_time_r2(self, checkpoint):
        x = stacks(6)
        tok = jepa_tokens(checkpoint, "cpu")(x)
        conf, _, mods = load_fnd(Path(checkpoint), "cpu")
        flat = FndCode(mods, conf.model.head_count).tokens(x)
        assert tok.shape == (6, TIMES, GRID * GRID, TOKEN_DIM)
        assert torch.equal(tok.flatten(1, 2), flat)
        assert time_r2(tok) == pytest.approx(
            float(jepa_time_r2(flat, TIMES)), rel=1e-12
        )

    @pytest.mark.parametrize(
        "half", ["left", "right", "top", "bottom", "early", "late"]
    )
    def test_a_half_sees_its_pixels_only(self, checkpoint, half):
        fn = jepa_halves(checkpoint, "cpu")
        x = stacks(3)
        y = stacks(3, seed=9)
        out = _outside(half)
        changed_out = torch.where(out, y, x)
        changed_in = torch.where(out, x, y)
        code = fn(x, half)
        assert code.shape == (3, TIMES * GRID * GRID // 2 * TOKEN_DIM)
        assert torch.equal(fn(changed_out, half), code)
        assert not torch.allclose(fn(changed_in, half), code)


# -- v2: 128 px half_sets, pa halves, and now --hires-data --pca ----------------


def _shrunk_pixel_halves(x: torch.Tensor, half: str) -> torch.Tensor:
    """Area-average 2 x 2 downsampling followed by ``pixel_halves`` (recovers
    the 64 px half pixels bit-for-bit on 2 x 2 enlarged frames)."""
    down = F.avg_pool2d(x.flatten(0, 1).double(), 2).unflatten(0, x.shape[:2])
    return pixel_halves(down.to(torch.uint8), half)


def _proj_hires_halves(out_dim: int):
    def factory(arg: str, device: str):
        dev = torch.device(device)
        cache: dict[int, torch.Tensor] = {}

        def fn(x: torch.Tensor, half: str) -> torch.Tensor:
            pix = _shrunk_pixel_halves(x, half).to(dev)
            in_dim = pix.shape[1]
            if in_dim not in cache:
                gen = torch.Generator().manual_seed(17 + out_dim)
                w = torch.randn(in_dim, out_dim, generator=gen) / math.sqrt(in_dim)
                cache[in_dim] = w.to(dev)
            return pix @ cache[in_dim]

        return fn

    return factory


wide_hires_halves = _proj_hires_halves(16)  # > TINY.pca_dim (4)
narrow_hires_halves = _proj_hires_halves(3)  # <= TINY.pca_dim (4), >= TINY.k (2)


def _tiny_sets_and_ref(
    conf, sets_dir, root, gconf, wconf, fconf, spacing, span, *, hires=None
):
    return width_eval.sets_and_ref(
        conf, sets_dir, root, gconf, WTINY, FILL_TINY, EVERY, SPAN, hires=hires
    )


def _build_pa_pair_ckpts(
    tmp_path: Path,
    *,
    shape_name: str,
    norm: str,
    enc_width: int = 128,
    enc_blocks: int = 3,
) -> tuple[Path, Path]:
    """Save step-0 and perturbed step-t PA+VAE checkpoints in one run dir."""
    conf = from_dict(small_conf())
    shape = tok_vae.SHAPES[shape_name]
    vae = tok_vae.build(shape, seed=1, device="cpu", width=WIDTH)
    mods = pa.build(
        conf,
        seed=2,
        norm=norm,
        enc_width=enc_width,
        enc_blocks=enc_blocks,
        pred_width=64,
        pred_blocks=1,
    )
    run = tmp_path / f"pa_{shape_name}_{norm}"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(to_dict(conf)))
    settings = {
        "vae": {
            "shape": {
                "name": shape.name,
                "patch": shape.patch,
                "channels": shape.channels,
            },
            "width": WIDTH,
        },
        "predictor": {"width": 64, "blocks": 1},
        "times": 4,
        "grid": 8,
        "norm": norm,
        "enc_width": enc_width,
        "enc_blocks": enc_blocks,
        "pullback": False,
        "causal": False,
        "final_ln": True,
    }
    (run / "pa.json").write_text(json.dumps(settings))
    ck0 = ckpt.save_eval(
        run, program="pa", group="iid", t=0.0, frame=0,
        modules={"vae": vae, **mods.modules()},
    )  # fmt: skip
    gen = torch.Generator().manual_seed(77)
    with torch.no_grad():
        for p in (*vae.parameters(), *mods.parameters()):
            p.add_(0.05 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    ckt = ckpt.save_eval(
        run, program="pa", group="iid", t=12.8, frame=128,
        modules={"vae": vae, **mods.modules()},
    )  # fmt: skip
    return ck0, ckt


class TestHiresHalfSets:
    def test_hires_shrinkage_oracle_matches_lo_bit_for_bit_and_rejects_shift(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(fnd_guard, "sets_and_ref", _tiny_sets_and_ref)
        root = tours_with_zurich(tmp_path / "d")
        frames = {
            v: U8Reader(root / v)[0 : len(U8Reader(root / v))] for v in videos(root)
        }
        hi = write_data(tmp_path / "hi", {v: enlarged(x) for v, x in frames.items()})
        conf = replace(jepa_conf_of(), device="cpu")
        sets_dir = tmp_path / "tlin"
        _sets_at(sets_dir, conf, root, TINY)

        want = half_sets(pixel_halves, conf, sets_dir, root, gconf=TINY)
        got = half_sets(
            _shrunk_pixel_halves, conf, sets_dir, root, gconf=TINY, hires=hi
        )

        assert torch.equal(got.blocks, want.blocks)
        assert got.n_blocks == want.n_blocks
        for split in ("ref", "train", "val", "eval"):
            for half in HALVES:
                assert len(want.codes[split][half]) > 0
                assert torch.equal(got.codes[split][half], want.codes[split][half]), (
                    split,
                    half,
                )

        shifted = write_data(
            tmp_path / "shift",
            {v: enlarged(torch.cat([x[1:], x[-1:]])) for v, x in frames.items()},
        )
        with pytest.raises(ValueError, match="differ from the places"):
            half_sets(
                _shrunk_pixel_halves, conf, sets_dir, root, gconf=TINY, hires=shifted
            )


class TestPACodesHalves:
    @pytest.mark.parametrize(
        ("shape_name", "norm"),
        [("t8c8", "pre"), ("t8c8", "peri"), ("t16c32", "hybrid"), ("t16c32", "pre-qk")],
    )
    def test_vae_and_h_halves_zero_leakage_and_comma_ckpt_init_h_at_vae(
        self, tmp_path, shape_name, norm
    ):
        enc_w = 128
        ck0, ckt = _build_pa_pair_ckpts(
            tmp_path, shape_name=shape_name, norm=norm, enc_width=enc_w, enc_blocks=3
        )
        fn_vae = pa.vae_halves(str(ckt), "cpu")
        fn_h = pa.h_halves(str(ckt), "cpu")
        fn_h0 = pa.h_halves(str(ck0), "cpu")
        fn_mix = pa.h_halves(f"{ck0},{ckt}", "cpu")
        _, _, _, mods0 = pa.load(ck0, "cpu")
        _, _, vaet, _ = pa.load(ckt, "cpu")

        x = stacks_u8(2, 8, 128, seed=3)
        y = stacks_u8(2, 8, 128, seed=11)
        toks_t = tok_vae.tokens(vaet, x)

        for half in HALVES:
            out = _outside_128(half)
            changed_out = torch.where(out, y, x)
            changed_in = torch.where(out, x, y)

            c_vae = fn_vae(x, half)
            c_h = fn_h(x, half)
            c_mix = fn_mix(x, half)
            assert c_vae.shape == (2, 128 * 32)
            assert c_h.shape == (2, 128 * enc_w)
            assert c_mix.shape == (2, 128 * enc_w)

            # Strict zero leakage from hidden half into visible half representation.
            assert torch.equal(fn_vae(changed_out, half), c_vae), (norm, half)
            assert torch.equal(fn_h(changed_out, half), c_h), (norm, half)
            assert torch.equal(fn_mix(changed_out, half), c_mix), (norm, half)
            assert not torch.allclose(fn_vae(changed_in, half), c_vae)
            assert not torch.allclose(fn_h(changed_in, half), c_h)

            # Comma-ckpt init-h@vae = step-0 encoder on step-t VAE tokens.
            keep = half_keep(half).flatten().nonzero().squeeze(1).expand(2, -1)
            with torch.no_grad():
                want_mix = pa.encode_pa(
                    mods0, toks_t, enc_w // HEAD_DIM, keep, times=4
                ).flatten(1)
            torch.testing.assert_close(c_mix, want_mix.float(), rtol=0, atol=0)
            assert not torch.equal(c_mix, fn_h0(x, half))
            assert not torch.equal(c_mix, c_h)

        for fn in (fn_vae, fn_h):
            with pytest.raises(ValueError, match="--hires-data"):
                fn(x[..., :64, :64], "left")
            with pytest.raises(ValueError, match="no half"):
                fn(x, "middle")


class TestNowCliHiresPca:
    def test_pca_half_fn_passthrough_and_projection(self):
        dev = torch.device("cpu")
        ref = stacks_u8(20, 8, 32, seed=4)
        raw_narrow = narrow_hires_halves("", "cpu")
        wrapped_narrow = _pca_half_fn(raw_narrow, ref, d=4, seed=0, dev=dev)
        for half in HALVES:
            assert torch.equal(wrapped_narrow(ref[:3], half), raw_narrow(ref[:3], half))

        raw_wide = wide_hires_halves("", "cpu")
        wrapped_a = _pca_half_fn(raw_wide, ref, d=4, seed=0, dev=dev)
        wrapped_b = _pca_half_fn(raw_wide, ref, d=4, seed=0, dev=dev)
        for half in HALVES:
            za = wrapped_a(ref[:3], half)
            zb = wrapped_b(ref[:3], half)
            assert za.shape == (3, 4) and torch.isfinite(za).all()
            assert torch.equal(za, zb)

    def test_cli_now_hires_and_pca_for_wide_and_narrow_codes_and_errors(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(fnd_guard, "sets_and_ref", _tiny_sets_and_ref)
        monkeypatch.setattr(fnd_guard, "GeomConf", lambda: TINY)

        root = tours_with_zurich(tmp_path / "d")
        frames = {
            v: U8Reader(root / v)[0 : len(U8Reader(root / v))] for v in videos(root)
        }
        hi = write_data(tmp_path / "hi", {v: enlarged(x) for v, x in frames.items()})
        conf = replace(jepa_conf_of(), device="cpu")
        run_dir = tmp_path / "cfg_run"
        run_dir.mkdir()
        (run_dir / "config.yaml").write_text(yaml.safe_dump(to_dict(conf)))
        sets_dir = tmp_path / "tlin"
        _sets_at(sets_dir, conf, root, TINY)
        out_dir = tmp_path / "out"
        me = "tests.vision.test_fnd_guard"

        # Wide half code (> pca_dim=4) with --pca and --hires-root produces all 6 pairs.
        target_wide = main(
            [
                "now",
                "--config", str(run_dir),
                "--sets", str(sets_dir),
                "--out", str(out_dir),
                "--root", str(root),
                "--hires-root", str(hi),
                "--places", "wide", f"{me}:wide_hires_halves", "",
                "--pca",
                "--device", "cpu",
            ]
        )  # fmt: skip
        rows_wide = json.loads(target_wide.read_text())
        assert len(rows_wide) == 6
        assert {r["axis"] for r in rows_wide} == {"now", "future", "past"}
        for r in rows_wide:
            assert r["part"] == "half" and r["code"] == "wide"
            for key in ("num_b", "copy_b", "clim_b"):
                vals = torch.tensor(r[key])
                assert torch.isfinite(vals).all() and (vals > 0).all()

        # Narrow half code (<= pca_dim=4) with --pca passes through cleanly.
        target_narrow = main(
            [
                "now",
                "--config", str(run_dir),
                "--sets", str(sets_dir),
                "--out", str(out_dir),
                "--root", str(root),
                "--hires-root", str(hi),
                "--places", "narrow", f"{me}:narrow_hires_halves", "",
                "--pca",
                "--device", "cpu",
            ]
        )  # fmt: skip
        rows_narrow = json.loads(target_narrow.read_text())
        assert len(rows_narrow) == 6
        assert all(r["part"] == "half" and r["code"] == "narrow" for r in rows_narrow)

        # --code pca with --hires-root / --hires-data raises ValueError.
        with pytest.raises(ValueError, match="places"):
            main(
                [
                    "now",
                    "--config", str(run_dir),
                    "--sets", str(sets_dir),
                    "--out", str(out_dir),
                    "--root", str(root),
                    "--hires-root", str(hi),
                    "--code", "pca",
                    "--device", "cpu",
                ]
            )  # fmt: skip

        # Both --code and --places, or neither, exits with SystemExit.
        for bad_flags in (
            ["--code", "pca", "--places", "wide", f"{me}:wide_hires_halves", ""],
            [],
        ):
            with pytest.raises(SystemExit):
                main(
                    [
                        "now",
                        "--config", str(run_dir),
                        "--sets", str(sets_dir),
                        "--out", str(out_dir),
                        "--root", str(root),
                        "--device", "cpu",
                        *bad_flags,
                    ]
                )  # fmt: skip
