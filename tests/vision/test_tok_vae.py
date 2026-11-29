"""Tests of the tubelet VAE (``exp.vision.tok_vae``): the tubelets and PA's
2 x 2 merge are permutations, a token sees its own tubelet only (bit for
bit), the ELBO of a constant VAE by hand, the standardized cache has each
channel's mean 0 and variance 1, the cache's pairs assemble a stack's
tokens, and a run, its cache and its code end to end."""

import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from exp.lib.video_io import U8Reader
from exp.vision.tok_vae import (
    SHAPES,
    Shape,
    Standardizer,
    TubeletVAE,
    build,
    cache_video,
    fit_stats,
    from_tubelets,
    load,
    main,
    merge,
    mu_fn,
    neg_elbo,
    split,
    stack_pairs,
    to_tubelets,
    vae_tokens,
)
from tests.vision.test_hi128 import write_data

WIDTH = 8  # the small VAE's convs


def stacks(b: int, n: int, s: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(256, (b, n, 3, s, s), generator=g, dtype=torch.uint8)


class TestTubelets:
    @pytest.mark.parametrize("patch", [8, 16])
    def test_round_trip(self, patch):
        x = torch.randn(2, 4, 3, 32, 32, dtype=torch.float64)
        t = to_tubelets(x, patch)
        g = 32 // patch
        assert t.shape == (2 * 2 * g * g, 6, patch, patch)
        assert torch.equal(from_tubelets(t, 2, 2, g), x)

    def test_a_tubelet_is_its_frames_and_square(self):
        x = torch.randn(2, 4, 3, 32, 32)
        t = to_tubelets(x, 16).reshape(2, 2, 2, 2, 6, 16, 16)  # (B, T, G, G, ...)
        b, j, r, c = 1, 1, 0, 1
        want = x[b, 2 * j : 2 * j + 2, :, 16 * r : 16 * r + 16, 16 * c : 16 * c + 16]
        assert torch.equal(t[b, j, r, c], want.reshape(6, 16, 16))


class TestMerge:
    @pytest.mark.parametrize("grid,channels", [(8, 32), (16, 8)])
    def test_split_inverts_merge(self, grid, channels):
        tok = torch.randn(3, 4, grid, grid, channels)
        m = merge(tok)
        assert m.shape == (3, 256, 32)
        assert torch.equal(split(m, channels), tok)

    def test_a_merged_token_is_its_square_time_major(self):
        tok = torch.randn(1, 4, 16, 16, 8)
        m = merge(tok)
        j, row, col, a, b, c = 2, 3, 5, 1, 0, 6
        omega = j * 64 + row * 8 + col
        assert (
            m[0, omega, (2 * a + b) * 8 + c] == tok[0, j, 2 * row + a, 2 * col + b, c]
        )


class TestClosed:
    @pytest.mark.parametrize("name", list(SHAPES))
    def test_a_tubelet_moves_its_token_alone(self, name):
        shape = SHAPES[name]
        torch.manual_seed(1)
        vae = TubeletVAE(shape, WIDTH)  # its rows of l drawn too (build zeroes them)
        s = 2 * shape.patch
        x = stacks(2, 4, s)
        y = x.clone()
        p = shape.patch
        y[1, 2:4, :, 0:p, p : 2 * p] = (
            255 - y[1, 2:4, :, 0:p, p : 2 * p]
        )  # (1, 1, 0, 1)
        with torch.no_grad():
            mu_x, lv_x = vae.posterior(x)
            mu_y, lv_y = vae.posterior(y)
        moved = torch.zeros(2, 2, 2, 2, dtype=torch.bool)
        moved[1, 1, 0, 1] = True
        for a, b in ((mu_x, mu_y), (lv_x, lv_y)):
            same = (a == b).all(-1)
            assert torch.equal(same, ~moved)

    @pytest.mark.parametrize("name", list(SHAPES))
    def test_a_token_moves_its_tubelet_alone(self, name):
        shape = SHAPES[name]
        vae = build(shape, seed=1, device="cpu", width=WIDTH)
        z = torch.randn(2, 2, 2, 2, shape.channels)
        z2 = z.clone()
        z2[0, 1, 1, 0] += 1.0
        with torch.no_grad():
            a = to_tubelets(vae.decode(z), shape.patch).reshape(2, 2, 2, 2, -1)
            b = to_tubelets(vae.decode(z2), shape.patch).reshape(2, 2, 2, 2, -1)
        same = (a == b).all(-1)
        moved = torch.zeros(2, 2, 2, 2, dtype=torch.bool)
        moved[0, 1, 1, 0] = True
        assert torch.equal(same, ~moved)


def constant_vae(shape: Shape, mu0: float, lv0: float, b: float) -> TubeletVAE:
    """The VAE whose $\\mu$, $\\ell$ are ``mu0``, ``lv0`` and $\\hat y$ is
    ``b`` everywhere (zero weights, those biases)."""
    vae = TubeletVAE(shape, WIDTH).double()
    with torch.no_grad():
        for m in (*vae.encoder, *vae.decoder):
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                assert m.bias is not None
                m.weight.zero_()
                m.bias.zero_()
        head, last = vae.encoder[-1], vae.decoder[-1]
        assert isinstance(head, nn.Linear) and isinstance(last, nn.Conv2d)
        head.bias[: shape.channels] = mu0
        head.bias[shape.channels :] = lv0
        assert last.bias is not None
        last.bias.fill_(b)
        vae.log_sigma.fill_(math.log(0.1))
    return vae


class TestElbo:
    def test_by_hand(self):
        shape = SHAPES["t8c8"]
        mu0, lv0, b = 0.3, -0.5, 0.25
        vae = constant_vae(shape, mu0, lv0, b)
        x = torch.full((2, 4, 3, 16, 16), 100, dtype=torch.uint8)
        u = torch.full(x.shape, 0.5, dtype=torch.float64)
        eps = torch.zeros(2, 2, 2, 2, 8, dtype=torch.float64)
        with torch.no_grad():
            out = neg_elbo(vae, x, u, eps)
        p = 4 * 3 * 16 * 16  # the values of a stack
        d = 2 * 2 * 2 * 8  # the latents of a stack
        sigma = 0.1
        y = 100.5 / 256
        nll = 0.5 * p * (y - b) ** 2 / sigma**2 + p * (math.log(sigma) +
                                                       0.5 * math.log(2 * math.pi))  # fmt: skip
        kl = d * 0.5 * (mu0**2 + math.exp(lv0) - 1 - lv0)
        assert float(out["nll"]) == pytest.approx(nll, rel=1e-6)
        assert float(out["kl"]) == pytest.approx(kl, rel=1e-6)
        assert float(out["loss"]) == pytest.approx(nll + kl, rel=1e-6)
        assert float(out["sq"]) == pytest.approx(p * (y - b) ** 2, rel=1e-6)
        per = 0.5 * (mu0**2 + math.exp(lv0) - 1 - lv0) * 2 * 2 * 2 * 2  # B T G G
        torch.testing.assert_close(out["kl_channels"],
                                   torch.full((8,), per, dtype=torch.float64))  # fmt: skip


class TestStandardize:
    def test_the_cache_is_mean_0_variance_1(self):
        g = torch.Generator().manual_seed(3)
        scale = torch.tensor([0.1, 1.0, 5.0, 20.0])
        shift = torch.tensor([-3.0, 0.0, 2.0, 50.0])
        mus = [(torch.randn(n, 2, 2, 4, generator=g) * scale + shift).half()
               for n in (7, 11, 5)]  # fmt: skip
        mean, std = fit_stats(mus)
        z = torch.cat([Standardizer(mean, std)(m).double().reshape(-1, 4) for m in mus])
        torch.testing.assert_close(z.mean(0), torch.zeros(4, dtype=torch.float64),
                                   atol=1e-6, rtol=0)  # fmt: skip
        torch.testing.assert_close(z.var(0, correction=0),
                                   torch.ones(4, dtype=torch.float64), atol=1e-5, rtol=0)  # fmt: skip


class TestCache:
    @pytest.mark.parametrize("name", list(SHAPES))
    def test_a_stacks_pairs_are_its_tokens(self, name):
        shape = SHAPES[name]
        vae = build(shape, seed=2, device="cpu", width=WIDTH)
        s = 2 * shape.patch
        frames = stacks(1, 21, s, seed=4)[0]  # a video of 21 frames
        mu = cache_video(vae, frames, batch=6)
        assert mu.shape == (20, 2, 2, shape.channels) and mu.dtype == torch.float16
        first = torch.tensor([0, 5, 13])
        x = torch.stack([frames[int(t) : int(t) + 8] for t in first])
        with torch.no_grad():
            want = vae.posterior(x)[0].half()  # (3, 4, G, G, C)
        got = mu[stack_pairs(first, 8)]
        assert stack_pairs(first, 8)[1].tolist() == [5, 7, 9, 11]
        torch.testing.assert_close(got.float(), want.float(), atol=2e-3, rtol=1e-3)

    def test_the_tokens_take_no_gradient(self):
        vae = build(SHAPES["t16c32"], seed=2, device="cpu", width=WIDTH)
        std = Standardizer(torch.zeros(32, dtype=torch.float64),
                           torch.ones(32, dtype=torch.float64))  # fmt: skip
        tok = vae_tokens(vae, std, stacks(2, 8, 128))
        assert tok.shape == (2, 256, 32) and not tok.requires_grad


def tours_128(root: Path, n: int = 24) -> Path:
    g = torch.Generator().manual_seed(0)
    return write_data(root, {
        v: torch.randint(256, (n, 3, 128, 128), generator=g, dtype=torch.uint8)
        for v in ("A", "B", "C", "Zurich")
    })  # fmt: skip


def train_run(root: Path, out: Path, shape: str) -> Path:
    main(["train", "--hires-data", root.name, "--root", str(root), "--shape", shape,
          "--lr", "1e-3", "--steps", "3", "--batch", "2", "--warmup", "1",
          "--val-every", "2", "--val-count", "4", "--width", str(WIDTH),
          "--log-every", "1", "--device", "cpu", "--out", str(out)])  # fmt: skip
    return out


class TestRun:
    def test_train_cache_and_code(self, tmp_path):
        root = tours_128(tmp_path / "d")
        run = train_run(root, tmp_path / "vae", "t8c8")
        rows = [json.loads(r) for r in (run / "val.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 2, 3]
        assert len(rows[-1]["kl_channels"]) == 8
        assert all(math.isfinite(r["val_loss"]) for r in rows)
        assert len((run / "train.jsonl").read_text().splitlines()) == 3
        assert sorted(p.name for p in (run / "recon").iterdir()) == [
            "000000.png", "000002.png", "000003.png"]  # fmt: skip
        ck = sorted((run / "ckpt").iterdir())[-1]
        cache = tmp_path / "cache"
        main(["cache", "--ckpt", str(ck), "--root", str(root), "--device", "cpu",
              "--out", str(cache)])  # fmt: skip
        stats = torch.load(cache / "stats.pt", weights_only=False)
        assert stats["videos"] == ["A", "B", "C"]
        assert stats["pairs"] == {"A": 23, "B": 23, "C": 23}
        vae, _ = load(ck, "cpu")
        x = U8Reader(root / "Zurich")[0:8][None]
        code = mu_fn(str(cache), "cpu")(x)
        std = Standardizer(stats["mean"], stats["std"])
        torch.testing.assert_close(code, vae_tokens(vae, std, x).flatten(1))
        assert code.shape == (1, 8192)
        with pytest.raises(ValueError, match="--hires-data"):
            mu_fn(str(cache), "cpu")(x[..., :64, :64])
        mean = torch.cat([torch.load(cache / f"{v}.pt").double().reshape(-1, 8)
                          for v in ("A", "B", "C")]).mean(0)  # fmt: skip
        torch.testing.assert_close(mean, stats["mean"])
