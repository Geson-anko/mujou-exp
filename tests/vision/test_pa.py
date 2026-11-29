"""Tests of PA (``exp.vision.pa``): the loss is of the hidden tokens alone,
the VAE takes no gradient of it, the cache's stacks are the VAE's tokens of
the same frames, the draws stay in a video, and a run and its code end to
end."""

import json
import math

import pytest
import torch
import yaml

from exp.lib.video_io import U8Reader
from exp.vision import fnd_jepa, tok_vae
from exp.vision.compose import from_dict
from exp.vision.jepa_iid import v16_config
from exp.vision.pa import MuStacks, build, h_fn, main, pa_terms
from tests.vision.test_tok_vae import WIDTH, stacks, tours_128, train_run

PA_WIDTH = 128  # the small PA's encoder (2 heads of 64)


def small_conf() -> dict:
    d = v16_config()
    d["device"] = "cpu"
    d["model"] |= {"width": PA_WIDTH, "patch": 8}
    return d


def mods_and_masks(arm: str = "S1"):
    conf = from_dict(small_conf())
    mods = build(conf, seed=0)
    gen = torch.Generator().manual_seed(1)
    hidden = fnd_jepa.draw_masks(4, 4, 8, fnd_jepa.ARMS[arm].timed, gen)[0]
    x = torch.randn(4, 256, 32, generator=gen)
    return conf, mods, hidden, x


class TestLoss:
    def test_the_visible_targets_take_no_part(self):
        conf, mods, hidden, x = mods_and_masks()
        heads = conf.model.head_count
        with torch.no_grad():
            base = pa_terms(mods, x, x, hidden, heads=heads, times=4)["loss"]
            y = torch.where(
                hidden[..., None], x, x + 10.0
            )  # every visible target moved
            same = pa_terms(mods, x, y, hidden, heads=heads, times=4)["loss"]
            z = torch.where(hidden[..., None], x + 1.0, x)  # every hidden target moved
            other = pa_terms(mods, x, z, hidden, heads=heads, times=4)["loss"]
        assert torch.equal(base, same)
        assert not torch.equal(base, other)

    def test_by_its_predictions(self):
        conf, mods, hidden, x = mods_and_masks("T0")
        heads = conf.model.head_count
        with torch.no_grad():
            out = pa_terms(mods, x, x, hidden, heads=heads, times=4)
        err = (out["predictions"] - x).double().square().mean(-1)
        per = (err * hidden).sum(1) / hidden.sum(1)
        torch.testing.assert_close(out["loss"].double(), per.mean(), rtol=1e-6, atol=0)

    def test_the_vae_takes_no_gradient(self):
        conf, mods, hidden, _ = mods_and_masks()
        vae = tok_vae.build(tok_vae.SHAPES["t8c8"], seed=3, device="cpu", width=WIDTH)
        std = tok_vae.Standardizer(torch.zeros(8, dtype=torch.float64),
                                   torch.ones(8, dtype=torch.float64))  # fmt: skip
        y = tok_vae.vae_tokens(vae, std, stacks(4, 8, 128))
        out = pa_terms(mods, y, y, hidden, heads=conf.model.head_count, times=4)
        out["loss"].backward()
        assert all(p.grad is None for p in vae.parameters())
        assert any(p.grad is not None for p in mods.parameters())


class TestStacks:
    @pytest.mark.parametrize("name", list(tok_vae.SHAPES))
    def test_the_cache_stack_is_the_vaes_tokens(self, name):
        shape = tok_vae.SHAPES[name]
        vae = tok_vae.build(shape, seed=2, device="cpu", width=WIDTH)
        frames = {v: stacks(1, n, 128, seed=i)[0]
                  for i, (v, n) in enumerate({"A": 12, "B": 15}.items())}  # fmt: skip
        mus = {v: tok_vae.cache_video(vae, f, batch=5) for v, f in frames.items()}
        mean, sd = tok_vae.fit_stats(list(mus.values()))
        std = tok_vae.Standardizer(mean, sd)
        ms = MuStacks(mus, std, 8, seed=0)
        ends = torch.tensor([7, 11, 14])
        got = ms.tokens(ms.at(1, ends))
        x = torch.stack([frames["B"][int(e) - 7 : int(e) + 1] for e in ends])
        want = tok_vae.vae_tokens(vae, std, x)
        torch.testing.assert_close(got, want, atol=5e-3, rtol=1e-3)

    def test_the_draws_stay_in_a_video(self):
        frames = {"A": 12, "B": 9, "C": 30}
        # each pair's "mu" names its video and first frame
        mus = {v: torch.stack([torch.full((1, 1, 2), 100.0 * i + g)
                               for g in range(n - 1)]).half()
               for i, (v, n) in enumerate(frames.items())}  # fmt: skip
        ms = MuStacks(mus, tok_vae.Standardizer(torch.zeros(2), torch.ones(2)), 8, 5)
        mu = ms.draw(400)[..., 0, 0, 0].double()  # (400, 4): pair numbers
        video, first = (mu // 100).long(), mu % 100
        assert (video == video[:, :1]).all()
        assert torch.equal(first - first[:, :1],
                           torch.tensor([0.0, 2, 4, 6]).expand(400, 4).double())  # fmt: skip
        lengths = torch.tensor(list(frames.values()))[video[:, 0]]
        assert (first[:, 3] + 1 <= lengths - 1).all()  # the stack's last frame is in
        assert set(video[:, 0].tolist()) == {0, 1, 2}


@pytest.mark.slow
class TestRun:
    def test_train_and_code(self, tmp_path):
        root = tours_128(tmp_path / "d")
        run = train_run(root, tmp_path / "vae", "t16c32")
        ck = sorted((run / "ckpt").iterdir())[-1]
        cache = tmp_path / "cache"
        tok_vae.main(["cache", "--ckpt", str(ck), "--root", str(root), "--device",
                      "cpu", "--out", str(cache)])  # fmt: skip
        cfg = tmp_path / "config.yaml"
        cfg.write_text(yaml.safe_dump(small_conf()))
        out = tmp_path / "pa"
        main(["--cache", str(cache), "--arm", "S1", "--lr", "1e-3", "--steps", "3",
              "--batch", "4", "--warmup", "1", "--log-every", "1", "--config", str(cfg),
              "--device", "cpu", "--out", str(out)])  # fmt: skip
        rows = [json.loads(r) for r in (out / "val.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [0, 3]
        assert all(math.isfinite(r["val_rel"]) and r["rank"] > 1 for r in rows)
        settings = json.loads((out / "pa.json").read_text())
        assert settings["vae"] == str(ck.resolve())
        assert settings["val"]["video"] in ("A", "B", "C")
        x = U8Reader(root / "Zurich")[0:8][None]
        code = h_fn(str(sorted((out / "ckpt").iterdir())[0]), "cpu")(x)
        assert code.shape == (1, 256 * PA_WIDTH)
        with pytest.raises(ValueError, match="--hires-data"):
            h_fn(str(sorted((out / "ckpt").iterdir())[0]), "cpu")(x[..., :64, :64])
