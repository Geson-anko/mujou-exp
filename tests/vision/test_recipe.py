"""``exp.vision.recipe`` against oracles: the foundation's recipe is
``fnd_terms``'s step (values and gradients) and ``jepa_iid --arm``'s run;
V-JEPA's recipe's error by hand of each stack alone (L1 of the full-width
targets of the EMA encoder); the EMA's update by its formula and its
target's blindness (no gradient, no reach of the hidden pixels); both masks
of a stack as the mean of each alone; the orthogonal $W$; the optimizer's
groups; a run's files and its checkpoint read back."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from exp.lib.sigreg import sigreg
from exp.vision.compose import to_dict
from exp.vision.eval import PCA_SEED
from exp.vision.fnd_dyn import code_fn
from exp.vision.fnd_jepa import (
    TOKEN_DIM,
    build_fnd,
    complete,
    context_index,
    encode,
    fnd_terms,
)
from exp.vision.geom_eval import GeomConf
from exp.vision.jepa import (
    Mix,
    Predictor,
    build_jepa,
    directions,
    jepa_mup_lr,
    jepa_mup_roles,
)
from exp.vision.jepa_eval import PCACode
from exp.vision.jepa_iid import main as iid_main
from exp.vision.models import early_fusion
from exp.vision.recipe import (
    FOUNDATION,
    HEAD_DIM,
    VJEPA,
    Recipe,
    build,
    ema_update,
    h_fn,
    load,
    main,
    optimizer,
    orthogonal,
    ramp,
    terms,
    tokens_fn,
)
from tests.vision.test_fnd_jepa import GRID, PATCH, TIMES, conf_of, masks, stacks
from tests.vision.test_jepa_iid import conf_of as iid_conf_of, random_tours

D = TIMES * GRID * GRID * TOKEN_DIM


def dirs_of(seed: int = 0):
    return directions(64, D, torch.Generator().manual_seed(seed))


def grads(mods) -> list[torch.Tensor]:
    return [
        torch.zeros_like(p) if p.grad is None else p.grad.clone()
        for p in mods.parameters()
    ]


class TestFoundation:
    @pytest.mark.parametrize("stop_grad", [False, True])
    @pytest.mark.parametrize("scaled", [False, True])
    def test_a_step_is_fnd_terms_values_and_gradients(self, stop_grad, scaled):
        conf = conf_of()
        x, hidden, dirs = stacks(4), masks(4), dirs_of()
        ell = torch.tensor([0.0, 1.0, 3.0, 7.0]) if scaled else None
        ref = build_fnd(conf, seed=0)
        want = fnd_terms(
            ref,
            x,
            hidden,
            dirs,
            0.3,
            heads=2,
            times=TIMES,
            ell=ell,
            stop_grad=stop_grad,
        )
        want["loss"].backward()
        recipe = replace(FOUNDATION, lam=0.3, stop_grad=stop_grad)
        parts = build(conf, recipe, seed=0)
        got = terms(parts, recipe, x, hidden, dirs, heads=2, times=TIMES, ell=ell)
        got["loss"].backward()
        for k in ("loss", "pred", "sigreg", "per", "z"):
            torch.testing.assert_close(got[k].detach(), want[k].detach())
        torch.testing.assert_close(got["targets"], want["tokens"])
        for a, b in zip(grads(parts.jepa), grads(ref), strict=True):
            torch.testing.assert_close(a, b)

    def test_a_run_is_jepa_iids_arm_run(self, tmp_path):
        root = random_tours(tmp_path / "d")
        conf = iid_conf_of()
        tours = replace(conf.data.tours, frames=8)
        conf = replace(conf, data=replace(conf.data, tours=tours))
        cfg = tmp_path / "fnd.yaml"
        cfg.write_text(yaml.safe_dump(to_dict(conf)))
        common = ["--config", str(cfg), "--lr", "1e-3", "--warmup", "2"]
        common += ["--directions", "64", "--batch", "4", "--s-max", "2"]
        common += ["--device", "cpu", "--root", str(root), "--arm", "Ss"]
        common += ["--steps", "3", "--log-every", "1", "--lam", "0.5"]
        iid_main([*common, "--out", str(tmp_path / "a")])
        main(
            [
                *common,
                "--recipe",
                "foundation",
                "--patch",
                "4",
                "--out",
                str(tmp_path / "b"),
            ]
        )
        a = [
            json.loads(r)
            for r in (tmp_path / "a" / "train.jsonl").read_text().splitlines()
        ]
        b = [
            json.loads(r)
            for r in (tmp_path / "b" / "train.jsonl").read_text().splitlines()
        ]
        assert len(a) == len(b) == 3
        for ra, rb in zip(a, b, strict=True):
            for k in ("loss", "pred", "sigreg", "grad_norm"):
                assert rb[k] == pytest.approx(ra[k], rel=1e-5), k


class TestVJEPA:
    def test_each_stacks_l1_error_by_hand_alone(self):
        conf = conf_of()
        parts = build(conf, VJEPA, seed=0)
        assert parts.ema is not None
        x, hidden = stacks(2), masks(4)  # (2B, |Ω|): both masks a stack
        got = terms(parts, VJEPA, x, hidden, dirs_of(), heads=2, times=TIMES)
        mods = parts.jepa
        with torch.no_grad():
            for i in range(4):
                b = i % 2
                img = early_fusion(x[b : b + 1])
                y = encode(parts.reader(), img, 2)  # the EMA's, full width
                mu = y.mean(-1, keepdim=True)
                var = (y - mu).square().mean(-1, keepdim=True)
                y = (y - mu) / (var + 1e-5).sqrt()  # standardized, no affine
                vis = (~hidden[i]).nonzero().flatten()[None]
                ctx = encode(mods, img, 2, vis)
                slot = context_index(hidden[i : i + 1])[2]
                y_hat = complete(mods, ctx, slot, hidden[i : i + 1], TIMES)
                err = (y_hat - y)[0, hidden[i]].abs().mean()
                torch.testing.assert_close(got["per"][i], err, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(got["pred"], got["per"].mean())
        torch.testing.assert_close(got["loss"], got["pred"])
        assert got["z"].shape == (2, 0) and got["sigreg"] == 0
        assert got["targets"].shape == (2, TIMES * GRID * GRID, conf.model.width)

    def test_the_layer_norm_undoes_the_encoders_last_gain_and_shift(self):
        parts = build(conf_of(), VJEPA, seed=0)
        assert parts.ema is not None
        last = [m for m in parts.ema.modules() if isinstance(m, nn.LayerNorm)][-1]
        with torch.no_grad():  # a learned gain and shift of the target side
            last.weight.fill_(0.5)
            last.bias.fill_(0.3)
        x, hidden = stacks(2), masks(4)
        y = terms(parts, VJEPA, x, hidden, dirs_of(), heads=2, times=TIMES)["targets"]
        mean, var = y.mean(-1), y.var(-1, unbiased=False)
        torch.testing.assert_close(mean, torch.zeros_like(mean), atol=1e-5, rtol=0)
        torch.testing.assert_close(var, torch.ones_like(var), atol=1e-3, rtol=0)
        off = replace(VJEPA, target_norm="none")
        raw = terms(parts, off, x, hidden, dirs_of(), heads=2, times=TIMES)["targets"]
        torch.testing.assert_close(raw.mean(-1), torch.full_like(mean, 0.3))
        torch.testing.assert_close(
            raw.var(-1, unbiased=False), torch.full_like(var, 0.25), atol=1e-3, rtol=0
        )

    def test_both_masks_are_the_mean_of_each_alone(self):
        parts = build(conf_of(), VJEPA, seed=0)
        x, hidden = stacks(2), masks(2)
        one = terms(parts, VJEPA, x, hidden, dirs_of(), heads=2, times=TIMES)
        two = terms(
            parts,
            VJEPA,
            x,
            torch.cat([hidden, hidden]),
            dirs_of(),
            heads=2,
            times=TIMES,
        )
        torch.testing.assert_close(two["per"], one["per"].repeat(2))
        torch.testing.assert_close(two["pred"], one["pred"])

    def test_the_ema_target_takes_no_gradient_and_hides_its_pixels(self):
        parts = build(conf_of(), VJEPA, seed=0)
        assert parts.ema is not None
        x = (stacks(2).float() / 255).requires_grad_()
        hidden = masks(2)
        terms(parts, VJEPA, x, hidden, dirs_of(), heads=2, times=TIMES)[
            "loss"
        ].backward()
        assert all(p.grad is None for p in parts.ema.parameters())
        assert x.grad is not None
        per = hidden.reshape(2, TIMES, GRID, GRID).repeat_interleave(2, 1)
        pix = per.repeat_interleave(PATCH, 2).repeat_interleave(PATCH, 3)
        hid = x.grad.permute(0, 2, 1, 3, 4)[pix[:, None].expand(-1, 3, -1, -1, -1)]
        assert torch.equal(hid, torch.zeros_like(hid))
        assert x.grad.abs().sum() > 0


class TestParts:
    def test_the_ema_update_is_its_formula(self):
        parts = build(conf_of(), VJEPA, seed=0)
        assert parts.ema is not None
        online = parts.jepa.encoder
        with torch.no_grad():
            for p in online.parameters():
                p.add_(torch.randn_like(p))
        before = [p.clone() for p in parts.ema.parameters()]
        ema_update(parts.ema, online, 1.0)
        for e, b in zip(parts.ema.parameters(), before, strict=True):
            assert torch.equal(e, b)
        ema_update(parts.ema, online, 0.25)
        for e, b, o in zip(
            parts.ema.parameters(), before, online.parameters(), strict=True
        ):
            torch.testing.assert_close(e, 0.25 * b + 0.75 * o)
        ema_update(parts.ema, online, 0.0)
        for e, o in zip(parts.ema.parameters(), online.parameters(), strict=True):
            torch.testing.assert_close(e, o)

    def test_the_ema_starts_as_the_encoder_and_the_full_predictor_maps_to_the_width(
        self,
    ):
        conf = conf_of()
        parts = build(conf, VJEPA, seed=0)
        assert parts.ema is not None
        for e, o in zip(
            parts.ema.parameters(), parts.jepa.encoder.parameters(), strict=True
        ):
            assert torch.equal(e, o) and not e.requires_grad
        # build_jepa's draw of a predictor to the width (its fixed R draws nothing)
        ref = build_jepa(conf, seed=0, token_dim=conf.model.width, proj="fixed")
        pred = parts.jepa.predictor
        assert isinstance(pred, Predictor)
        assert pred.out.out_features == conf.model.width
        for a, b in zip(pred.parameters(), ref.predictor.parameters(), strict=True):
            assert torch.equal(a, b)

    def test_the_orthogonal_w_is_orthogonal_of_its_seed(self):
        w = orthogonal(256, 7)
        torch.testing.assert_close(w @ w.T, torch.eye(256), atol=1e-5, rtol=0)
        assert torch.equal(w, orthogonal(256, 7))
        parts = build(conf_of(), replace(FOUNDATION, mix="orthogonal"), seed=0)
        assert isinstance(parts.jepa.mix, Mix)
        assert torch.equal(parts.jepa.mix.weight, orthogonal(D, 61))

    def test_the_optimizer_decays_the_matrices_only_at_mups_rates(self):
        conf = conf_of()
        parts = build(conf, VJEPA, seed=0)
        opt = optimizer(parts, conf, 1e-3)
        roles = jepa_mup_roles(parts.jepa)
        mult = jepa_mup_lr(parts.jepa, conf.model.width)
        seen = 0
        for g in opt.param_groups:
            for p in g["params"]:
                assert g["decay"] == (roles[p] != "vector")
                assert g["mult"] == mult[p]
                seen += 1
        assert seen == len(parts.jepa.parameters())

    def test_ramp_is_the_line(self):
        assert ramp(0, 10, (0.04, 0.4)) == pytest.approx(0.04)
        assert ramp(5, 10, (0.04, 0.4)) == pytest.approx(0.22)
        assert ramp(10, 10, (0.04, 0.4)) == pytest.approx(0.4)

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"target": "half"}, "target"),
            ({"target_norm": "batch"}, "target_norm"),
            ({"lam": 0.5, "sigreg_on": "none"}, "without SIGReg"),
            ({"target_from": "ema", "stop_grad": False}, "stop_grad"),
            ({"lam": 1.5}, "lam"),
            ({"ema": (0.9, 1.1)}, "momenta"),
        ],
    )
    def test_bad_recipes_are_refused(self, change, match):
        with pytest.raises(ValueError, match=match):
            replace(Recipe(), **change).check()


def vjepa_run(root: Path, tmp_path: Path) -> Path:
    """A 3-step run of V-JEPA's recipe on the tiny tours (stacks of 8 frames
    of 16 px, patch 4)."""
    conf = iid_conf_of()
    tours = replace(conf.data.tours, frames=8)
    conf = replace(conf, data=replace(conf.data, tours=tours))
    cfg = tmp_path / "fnd.yaml"
    cfg.write_text(yaml.safe_dump(to_dict(conf)))
    out = tmp_path / "r"
    main(
        [
            "--recipe", "vjepa", "--config", str(cfg), "--arm", "T0",
            "--lr", "1e-3", "--warmup", "2", "--batch", "4", "--steps", "3",
            "--log-every", "1", "--patch", "4", "--device", "cpu",
            "--root", str(root), "--out", str(out),
        ]
    )  # fmt: skip
    return out


class TestRun:
    def test_a_vjepa_run_writes_its_rows_and_reads_back(self, tmp_path):
        out = vjepa_run(random_tours(tmp_path / "d"), tmp_path)
        settings = json.loads((out / "recipe.json").read_text())
        assert settings["recipe"]["target_from"] == "ema"
        rows = [json.loads(r) for r in (out / "train.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == [1, 2, 3]
        assert rows[0]["wd"] == pytest.approx(0.04)
        assert rows[-1]["wd"] == pytest.approx(0.04 + 0.36 * 2 / 3)
        assert all(r["sigreg"] == 0 for r in rows)
        vals = [json.loads(r) for r in (out / "val.jsonl").read_text().splitlines()]
        assert [v["step"] for v in vals] == [0, 3]
        assert all(v["y_var"] > 0 and v["rank"] > 1 for v in vals)
        last = sorted((out / "ckpt").glob("*.pt"))[-1]
        _, got, parts = load(last, "cpu")
        assert got["recipe"] == settings["recipe"]
        assert parts.ema is not None
        # the EMA moved off the encoder it started as (momentum < 1)
        moved = any(
            not torch.equal(e, o)
            for e, o in zip(
                parts.ema.parameters(), parts.jepa.encoder.parameters(), strict=True
            )
        )
        assert moved


class TestCode:
    def test_h_fn_is_the_read_encoders_every_token(self, tmp_path):
        root = random_tours(tmp_path / "d")
        out = vjepa_run(root, tmp_path)
        last = sorted((out / "ckpt").glob("*.pt"))[-1]
        conf, _, parts = load(last, "cpu")
        x = torch.randint(256, (3, 8, 3, 16, 16), dtype=torch.uint8)
        got = h_fn(str(last), "cpu")(x)
        assert parts.ema is not None
        want = encode(parts.reader(), early_fusion(x), conf.model.head_count).flatten(1)
        torch.testing.assert_close(got, want)
        not_online = encode(parts.jepa, early_fusion(x), conf.model.head_count)
        assert not torch.equal(got, not_online.flatten(1))

    def test_tokens_fn_is_h_by_time_and_place(self, tmp_path):
        root = random_tours(tmp_path / "d")
        out = vjepa_run(root, tmp_path)
        last = sorted((out / "ckpt").glob("*.pt"))[-1]
        conf, _, parts = load(last, "cpu")
        x = torch.randint(256, (3, 8, 3, 16, 16), dtype=torch.uint8)
        got = tokens_fn(str(last), "cpu")(x)
        h = encode(parts.reader(), early_fusion(x), conf.model.head_count)
        assert got.shape == (3, TIMES, GRID * GRID, conf.model.width)
        torch.testing.assert_close(got.flatten(1, 2), h)

    def test_places_pca_is_pcas_rule_of_the_code(self, tmp_path):
        root = random_tours(tmp_path / "d")
        out = vjepa_run(root, tmp_path)
        last = sorted((out / "ckpt").glob("*.pt"))[-1]
        conf = load(last, "cpu")[0]
        ref = torch.randint(256, (40, 8, 3, 16, 16), dtype=torch.uint8)
        gconf = GeomConf(pca_dim=8)
        arg = f"exp.vision.recipe:h_fn={last}"
        got = code_fn("places-pca", conf, ref, arg=arg, gconf=gconf)
        gen = torch.Generator().manual_seed(conf.seed + PCA_SEED)
        want = PCACode.fit(h_fn(str(last), "cpu"), ref, 8, gen=gen, device="cpu").mu
        x = ref[:5]
        torch.testing.assert_close(got(x), want(x))
        assert got(x).shape == (5, 8)


class TestHead:
    @pytest.mark.parametrize("on", ["pooled", "tokens"])
    def test_sigreg_of_the_head_of_the_online_tokens(self, on):
        recipe = replace(VJEPA, sigreg_on=on, lam=0.05)
        parts = build(conf_of(), recipe, seed=0)
        assert parts.head is not None and parts.ema is not None
        x, hidden = stacks(2), masks(4)
        dirs = directions(16, HEAD_DIM, torch.Generator().manual_seed(3))
        got = terms(parts, recipe, x, hidden, dirs, heads=2, times=TIMES)
        h = encode(parts.jepa, early_fusion(x), 2)  # the online encoder's
        rows = h.mean(1) if on == "pooled" else h.flatten(0, 1)
        z = parts.head(rows)
        assert z.shape == ((2 if on == "pooled" else 2 * TIMES * GRID * GRID), HEAD_DIM)
        torch.testing.assert_close(got["z"], z.detach())
        torch.testing.assert_close(got["sigreg"], sigreg(z, z[:0], dirs))
        alone = terms(parts, VJEPA, x, hidden, dirs[:, :0], heads=2, times=TIMES)
        torch.testing.assert_close(got["pred"], alone["pred"])  # the same targets
        torch.testing.assert_close(
            got["loss"], 0.95 * got["pred"] + 0.05 * got["sigreg"]
        )

    def test_sigreg_moves_the_encoder_and_the_head_but_not_the_ema(self):
        recipe = replace(VJEPA, sigreg_on="pooled", lam=1.0, masks="both")
        parts = build(conf_of(), recipe, seed=0)
        assert parts.head is not None and parts.ema is not None
        dirs = directions(16, HEAD_DIM, torch.Generator().manual_seed(3))
        out = terms(parts, recipe, stacks(4), masks(8), dirs, heads=2, times=TIMES)
        out["loss"].backward()  # lam 1: SIGReg alone
        assert all(p.grad is not None for p in parts.head.parameters())
        enc = [p.grad for p in parts.jepa.encoder.parameters()]
        assert any(g is not None and g.abs().sum() > 0 for g in enc)
        assert all(p.grad is None for p in parts.ema.parameters())

    def test_the_optimizer_moves_every_learned_parameter_once(self):
        recipe = replace(VJEPA, sigreg_on="tokens", lam=0.05)
        parts = build(conf_of(), recipe, seed=0)
        assert parts.head is not None
        opt = optimizer(parts, conf_of(), 1e-3)
        moved = [p for g in opt.param_groups for p in g["params"]]
        assert len(moved) == len({id(p) for p in moved}) == len(parts.learned())
        for g in opt.param_groups:
            if any(p is q for p in g["params"] for q in parts.head.parameters()):
                assert g["mult"] == 1.0
                assert g["decay"] == all(p.dim() == 2 for p in g["params"])
