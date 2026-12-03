"""Unit tests for VAE -> PA v2 operational tools (``worker.py`` and ``judge_v2.py``)."""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from exp.vision.results.vae_pa import eval_v2_pillars, judge_v2, worker

LAGS = [1, 2, 4, 8, 16, 32]


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _lin_rows(
    fut_copy: float,
    fut_clim: float,
    past_copy: float,
    past_clim: float,
) -> list[dict[str, Any]]:
    """Build synthetic ``fnd_dyn lin`` rows whose exact mean_log equals the given values."""

    def _make_set(r_copy: float, r_clim: float) -> dict[str, Any]:
        # Using constant ratios across lags ensures exact mean_log == log(r).
        val = {
            "num": [r_copy * r_clim] * len(LAGS),
            "copy": [r_clim] * len(LAGS),
            "clim": [r_copy] * len(LAGS),
            "n": 100.0,
        }
        # 2 blocks per lag on Zurich, same exact total ratios.
        zurich = {
            "num_b": [[0.4 * r_copy * r_clim, 0.6 * r_copy * r_clim] for _ in LAGS],
            "copy_b": [[0.4 * r_clim, 0.6 * r_clim] for _ in LAGS],
            "clim_b": [[0.4 * r_copy, 0.6 * r_copy] for _ in LAGS],
            "n_b": [40.0, 60.0],
        }
        return {"val": val, "zurich": zurich}

    return [
        {
            "part": "lin",
            "dir": "future",
            "lags": LAGS,
            "alpha": [1.0] * len(LAGS),
            "scale": [1.0] * len(LAGS),
            "sets": _make_set(math.exp(fut_copy), math.exp(fut_clim)),
        },
        {
            "part": "lin",
            "dir": "past",
            "lags": LAGS,
            "alpha": [1.0] * len(LAGS),
            "scale": [1.0] * len(LAGS),
            "sets": _make_set(math.exp(past_copy), math.exp(past_clim)),
        },
    ]


def _gru_rows(
    direction: str,
    layers: int,
    log_copy: float,
    log_clim: float,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Build synthetic ``fnd_dyn gru`` rows matching real output schema."""
    rc = math.exp(log_copy)
    rm = math.exp(log_clim)
    val = {
        "num": [rc * rm] * len(LAGS),
        "copy": [rm] * len(LAGS),
        "clim": [rc] * len(LAGS),
        "n": 100.0,
    }
    zurich = {
        "num_b": [[0.5 * rc * rm, 0.5 * rc * rm] for _ in LAGS],
        "copy_b": [[0.5 * rm, 0.5 * rm] for _ in LAGS],
        "clim_b": [[0.5 * rc, 0.5 * rc] for _ in LAGS],
        "n_b": [50.0, 50.0],
    }
    return [
        {
            "part": "gru",
            "dir": direction,
            "layers": layers,
            "seed": seed,
            "lags": LAGS,
            "val_curve": [1.0, 0.8],
            "best": 1,
            "epochs": 2,
            "params": 1000,
            "sets": {"val": val, "zurich": zurich},
        }
    ]


def _now_rows(
    spatial_copy: Sequence[float],
    spatial_clim: Sequence[float],
    temporal_copy: Sequence[float] = (-0.2, -0.2),
    temporal_clim: Sequence[float] = (-0.1, -0.1),
) -> list[dict[str, Any]]:
    """Build synthetic ``fnd_guard now`` rows matching real output schema."""
    rows: list[dict[str, Any]] = []
    for (src, dst), lc, lm in zip(
        judge_v2.SPATIAL_PAIRS, spatial_copy, spatial_clim, strict=True
    ):
        rc, rm = math.exp(lc), math.exp(lm)
        rows.append(
            {
                "part": "half",
                "axis": "now",
                "src": src,
                "dst": dst,
                "alpha": 1.0,
                "scale": 1.0,
                "val_scales": [1.0],
                "num_b": [0.3 * rc * rm, 0.7 * rc * rm],
                "copy_b": [0.3 * rm, 0.7 * rm],
                "clim_b": [0.3 * rc, 0.7 * rc],
                "n_b": [30.0, 70.0],
            }
        )
    for (src, dst), axis, lc, lm in zip(
        judge_v2.TEMPORAL_PAIRS,
        ("future", "past"),
        temporal_copy,
        temporal_clim,
        strict=True,
    ):
        rc, rm = math.exp(lc), math.exp(lm)
        rows.append(
            {
                "part": "half",
                "axis": axis,
                "src": src,
                "dst": dst,
                "alpha": 1.0,
                "scale": 1.0,
                "val_scales": [1.0],
                "num_b": [0.5 * rc * rm, 0.5 * rc * rm],
                "copy_b": [0.5 * rm, 0.5 * rm],
                "clim_b": [0.5 * rc, 0.5 * rc],
                "n_b": [50.0, 50.0],
            }
        )
    return rows


def _content_rows(val_err: float) -> list[dict[str, Any]]:
    return [
        {
            "part": "content",
            "alpha": 1.0,
            "scale": 1.0,
            "val_scales": [val_err * 1.2, val_err],
            "err_b": [10.0],
            "den_b": [100.0],
            "n_b": [10.0],
            "derr_b": [5.0],
            "dden_b": [20.0],
            "dn_b": [9.0],
        }
    ]


def _populate_code(
    eval_dir: Path,
    code: str,
    *,
    lin: tuple[float, float, float, float],
    content: float = 10.0,
    gru_fut: tuple[float, float] | None = None,
    gru_past: tuple[float, float] | None = None,
    now_spatial: tuple[float, float] | None = None,
    layers: int = 2,
    seed: int = 0,
) -> None:
    _write_json(eval_dir / "lin" / f"{code}.json", _lin_rows(*lin))
    _write_json(eval_dir / "content" / f"{code}.json", _content_rows(content))
    if gru_fut is not None:
        _write_json(
            eval_dir / "gru" / code / f"L{layers}-future-s{seed}.json",
            _gru_rows("future", layers, *gru_fut, seed=seed),
        )
    if gru_past is not None:
        _write_json(
            eval_dir / "gru" / code / f"L{layers}-past-s{seed}.json",
            _gru_rows("past", layers, *gru_past, seed=seed),
        )
    if now_spatial is not None:
        _write_json(
            eval_dir / "now" / f"{code}.json",
            _now_rows((now_spatial[0],) * 4, (now_spatial[1],) * 4),
        )


def _setup_v2_workspace(
    tmp_path: Path,
    *,
    pa_final_lin: tuple[float, float, float, float] = (-0.50, -0.25, -0.48, -0.24),
    pa_2000_lin: tuple[float, float, float, float] = (-0.50, -0.25, -0.48, -0.24),
    pa_0_lin: tuple[float, float, float, float] = (-0.40, -0.15, -0.38, -0.14),
    vae_final_lin: tuple[float, float, float, float] = (-0.45, -0.20, -0.43, -0.19),
    ctrl_lin: tuple[float, float, float, float] = (-0.44, -0.19, -0.42, -0.18),
    pa_final_p1: tuple[float, float] | None = (-0.55, -0.30),
    pa_final_p2: tuple[float, float] | None = (-0.52, -0.28),
    pa_final_p3: tuple[float, float] | None = (-0.60, -0.45),
    vae_final_p1: tuple[float, float] | None = (-0.48, -0.22),
    vae_final_p2: tuple[float, float] | None = (-0.46, -0.21),
    vae_final_p3: tuple[float, float] | None = (-0.50, -0.35),
    init_h_p1: tuple[float, float] | None = (-0.42, -0.18),
    init_h_p2: tuple[float, float] | None = (-0.41, -0.17),
    init_h_p3: tuple[float, float] | None = (-0.45, -0.30),
    ctrl_p1: tuple[float, float] | None = (-0.47, -0.21),
    ctrl_p2: tuple[float, float] | None = (-0.45, -0.20),
    ctrl_p3: tuple[float, float] | None = (-0.49, -0.34),
    used: int = 8,
    rank: float = 12.5,
) -> tuple[Path, Path]:
    """Create a complete synthetic workspace where ``pca`` is much better than PA."""
    root = tmp_path / "exp"
    ref = tmp_path / "ref"
    eval_dir = root / "eval"
    name = "v2-peri-gs-t8"

    _write_json(
        root / "spec.json",
        [
            {
                "name": name,
                "shape": "t8c8",
                "arm": "Gs",
                "lr": "1e-3",
                "steps": 6000,
                "batch": 128,
                "seed": 0,
                "extra_args": ["--norm", "peri", "--s-max", "8", "--pa-lr", "3e-4"],
                "program": "exp.vision.pa",
                "eval_fn": "exp.vision.pa:h_fn",
            }
        ],
    )

    val_file = root / "runs" / name / "val.jsonl"
    val_file.parent.mkdir(parents=True, exist_ok=True)
    val_file.write_text(
        json.dumps(
            {
                "step": 6000,
                "val_mse": 0.0075,
                "used": used,
                "val_rel": 0.25,
                "rank": rank,
            }
        )
        + "\n"
    )

    # PCA is deliberately MUCH stronger than PA on every metric (reference only).
    _populate_code(
        ref,
        "pca",
        lin=(-0.90, -0.80, -0.90, -0.80),
        content=8.0,
        gru_fut=(-0.95, -0.85),
        gru_past=(-0.95, -0.85),
        now_spatial=(-0.99, -0.95),
        seed=6001,
    )
    _populate_code(
        ref,
        "mean8",
        lin=(-0.47, -0.24, -0.47, -0.24),
        content=8.5,
        gru_fut=(-0.49, -0.27),
        gru_past=(-0.49, -0.27),
        now_spatial=(-0.55, -0.40),
        seed=6001,
    )

    _populate_code(
        eval_dir,
        f"pa-{name}-0",
        lin=pa_0_lin,
        content=11.0,
        gru_fut=init_h_p1,
        gru_past=init_h_p2,
        now_spatial=init_h_p3,
    )
    _populate_code(
        eval_dir,
        f"pa-{name}-2000",
        lin=pa_2000_lin,
        content=10.2,
    )
    _populate_code(
        eval_dir,
        f"pa-{name}-6000",
        lin=pa_final_lin,
        content=10.0,
        gru_fut=pa_final_p1,
        gru_past=pa_final_p2,
        now_spatial=pa_final_p3,
    )
    _populate_code(
        eval_dir,
        f"vae-{name}-6000",
        lin=vae_final_lin,
        content=10.5,
        gru_fut=vae_final_p1,
        gru_past=vae_final_p2,
        now_spatial=vae_final_p3,
    )
    _populate_code(
        eval_dir,
        f"inith-at-vae-{name}",
        lin=ctrl_lin,
        content=10.4,
        gru_fut=ctrl_p1,
        gru_past=ctrl_p2,
        now_spatial=ctrl_p3,
    )
    return root, ref


class TestStep0Key:
    def test_separates_norm_width_blocks_and_beta_for_pa(self):
        base = worker.TrainSpec("a", "t8c8", "Gs", "1e-3")
        pre_explicit = worker.TrainSpec(
            "a", "t8c8", "Gs", "1e-3", extra_args=("--norm", "pre")
        )
        peri = worker.TrainSpec(
            "a", "t8c8", "Gs", "1e-3", extra_args=("--norm", "peri")
        )
        hyb = worker.TrainSpec(
            "a", "t8c8", "Gs", "1e-3", extra_args=("--norm", "hybrid")
        )
        pqk = worker.TrainSpec(
            "a", "t8c8", "Gs", "1e-3", extra_args=("--norm", "pre-qk")
        )
        wide = worker.TrainSpec(
            "a", "t8c8", "Gs", "1e-3", extra_args=("--enc-width", "384")
        )
        deep = worker.TrainSpec(
            "a", "t8c8", "Gs", "1e-3", extra_args=("--enc-blocks", "8")
        )
        beta_half = worker.TrainSpec(
            "a", "t8c8", "Gs", "1e-3", extra_args=("--beta", "0.5")
        )
        beta_one = worker.TrainSpec(
            "a", "t8c8", "Gs", "1e-3", extra_args=("--beta", "1")
        )

        # Default norm ("pre") and default beta (1.0) match explicit values.
        assert worker._step0_key(base, "pa") == worker._step0_key(pre_explicit, "pa")
        assert worker._step0_key(base, "pa") == worker._step0_key(beta_one, "pa")

        # All distinct encoder norm / width / depth / beta configs produce unique keys.
        distinct = [base, peri, hyb, pqk, wide, deep, beta_half]
        keys = [worker._step0_key(s, "pa") for s in distinct]
        assert len(set(keys)) == len(distinct)

    def test_vae_key_and_p1_dedup_unchanged(self):
        s_pre = worker.TrainSpec(
            "a", "t8c8", "Gs", "1e-3", extra_args=("--norm", "pre")
        )
        s_peri = worker.TrainSpec(
            "b", "t8c8", "Gs", "1e-3", extra_args=("--norm", "peri")
        )
        assert worker._step0_key(s_pre, "vae") == worker._step0_key(s_peri, "vae")

        # Existing P1 specs differing only in --lr still share the step-0 key.
        p1 = {s.name: s for s in worker.p1_specs()}
        assert worker._step0_key(p1["t8c8-S1-lr1e-4"], "pa") == worker._step0_key(
            p1["t8c8-S1-lr1e-3"], "pa"
        )

    def test_separates_pred_blocks_for_pa_and_defaults_to_four(self):
        base = worker.TrainSpec("a", "t8c8", "G2", "1e-3")
        pb4 = worker.TrainSpec(
            "a", "t8c8", "G2", "1e-3", extra_args=("--pred-blocks", "4")
        )
        pb1 = worker.TrainSpec(
            "a", "t8c8", "G2", "1e-3", extra_args=("--pred-blocks", "1")
        )
        pb2 = worker.TrainSpec(
            "a", "t8c8", "G2", "1e-3", extra_args=("--pred-blocks", "2")
        )
        assert worker._step0_key(base, "pa") == worker._step0_key(pb4, "pa")
        assert len({worker._step0_key(s, "pa") for s in (base, pb1, pb2)}) == 3
        assert worker._step0_key(pb1, "vae") == worker._step0_key(pb2, "vae")


class TestV2S2Specs:
    def test_five_arms_match_stage2_g2_plan_and_lpt_order(self):
        specs = worker.v2s2_specs()
        assert len(specs) == 5
        assert [s.name for s in specs] == [
            "v2g2-pc-hyb-pb1",
            "v2g2-hyb-pb1-s512",
            "v2g2-hyb-pb1",
            "v2g2-hyb-pb2",
            "v2g2-hyb-pb1-b2",
        ]
        by_name = {s.name: s for s in specs}

        assert sum(s.program == "exp.vision.pa_pc" for s in specs) == 1
        assert sum(s.program == "exp.vision.pa" for s in specs) == 4

        expected = {
            "v2g2-pc-hyb-pb1": ("exp.vision.pa_pc", "1", None, None, None),
            "v2g2-hyb-pb1-s512": ("exp.vision.pa", "1", "512", "8", None),
            "v2g2-hyb-pb1": ("exp.vision.pa", "1", None, None, None),
            "v2g2-hyb-pb2": ("exp.vision.pa", "2", None, None, None),
            "v2g2-hyb-pb1-b2": ("exp.vision.pa", "1", None, None, "2.0"),
        }
        for name, (prog, pb, enc_w, enc_b, beta) in expected.items():
            s = by_name[name]
            assert s.shape == "t8c8"
            assert s.arm == "G2"
            assert s.lr == "1e-3"
            assert s.program == prog
            assert s.eval_fn == "exp.vision.pa:h_fn"
            assert "--layer-scale" not in s.extra_args
            assert "--no-final-ln" not in s.extra_args
            assert "--pullback" not in s.extra_args
            assert "--causal" not in s.extra_args
            assert worker._opt_arg(s.extra_args, "--norm") == "hybrid"
            assert worker._opt_arg(s.extra_args, "--s-max") == "8"
            assert worker._opt_arg(s.extra_args, "--pa-lr") == "3e-4"
            assert worker._opt_arg(s.extra_args, "--pred-blocks") == pb
            assert worker._opt_arg(s.extra_args, "--enc-width") == enc_w
            assert worker._opt_arg(s.extra_args, "--enc-blocks") == enc_b
            assert worker._opt_arg(s.extra_args, "--beta") == beta

        # All 5 runs have distinct PA step-0 keys (including pb1 vs pb2 separation).
        assert len({worker._step0_key(s, "pa") for s in specs}) == 5

    def test_init_preset_v2s2_writes_and_reloads_spec_json(self, tmp_path):
        worker.main(["init", "--root", str(tmp_path), "--preset", "v2s2"])
        assert worker._load_specs(tmp_path) == worker.v2s2_specs()


class TestV2S1aSpecs:
    def test_five_arms_match_stage1a_plan(self):
        specs = worker.v2s1a_specs()
        assert len(specs) == 5
        by_name = {s.name: s for s in specs}
        assert list(by_name) == [
            "v2-peri-gs-t8",
            "v2-hyb-gs-t8",
            "v2-pqk-gs-t8",
            "v2-pre-gs-t8",
            "v2-peri-g-t8",
        ]

        expected_norms = {
            "v2-peri-gs-t8": ("Gs", "peri", True),
            "v2-hyb-gs-t8": ("Gs", "hybrid", True),
            "v2-pqk-gs-t8": ("Gs", "pre-qk", True),
            "v2-pre-gs-t8": ("Gs", "pre", True),
            "v2-peri-g-t8": ("G", "peri", False),
        }
        for name, (arm, norm, has_smax) in expected_norms.items():
            s = by_name[name]
            assert s.shape == "t8c8"
            assert s.arm == arm
            assert s.lr == "1e-3"
            assert s.program == "exp.vision.pa"
            assert s.eval_fn == "exp.vision.pa:h_fn"
            assert "--layer-scale" not in s.extra_args
            assert "--no-final-ln" not in s.extra_args
            assert worker._opt_arg(s.extra_args, "--norm") == norm
            assert worker._opt_arg(s.extra_args, "--pa-lr") == "3e-4"
            if has_smax:
                assert worker._opt_arg(s.extra_args, "--s-max") == "8"
            else:
                assert "--s-max" not in s.extra_args

        # All 5 runs have distinct PA step-0 keys (never falsely deduplicated).
        pa_keys = {worker._step0_key(s, "pa") for s in specs}
        assert len(pa_keys) == 5

    def test_init_preset_writes_and_reloads_spec_json(self, tmp_path):
        worker.main(["init", "--root", str(tmp_path), "--preset", "v2s1a"])
        loaded = worker._load_specs(tmp_path)
        assert loaded == worker.v2s1a_specs()


class TestKeepFinalCodes:
    @pytest.mark.parametrize(
        ("code", "expected"),
        [
            ("pa-v2-peri-gs-t8-0", True),
            ("vae-v2-peri-gs-t8-0", True),
            ("pa-v2-peri-gs-t8-6000", True),
            ("vae-v2-peri-gs-t8-6000", True),
            ("inith-at-vae-v2-peri-gs-t8", True),
            ("pa-v2-peri-gs-t8-1000", False),
            ("pa-v2-peri-gs-t8-2000", False),
            ("vae-v2-peri-gs-t8-4000", False),
        ],
    )
    def test_should_keep_code(self, code, expected):
        assert worker._should_keep_code(code) is expected

    def test_finalize_keeps_and_links_final_codes_only_when_enabled(self, tmp_path):
        eval_dir = tmp_path / "eval"
        for sub in ("codes", "lin", "content"):
            (eval_dir / sub).mkdir(parents=True)

        # Case 1: keep_final_codes=True keeps -0 code and mirrors to sibling.
        code0 = "vae-runA-0"
        mirror0 = "vae-runB-0"
        (eval_dir / "codes" / f"{code0}.pt").write_bytes(b"payload0")
        (eval_dir / "lin" / f"{code0}.json").write_text("[]")
        (eval_dir / "content" / f"{code0}.json").write_text("[]")
        worker._finalize_code_files(code0, eval_dir, [code0, mirror0], True)
        assert (eval_dir / "codes" / f"{code0}.pt").exists()
        mirror_pt = eval_dir / "codes" / f"{mirror0}.pt"
        assert mirror_pt.exists()
        assert mirror_pt.read_bytes() == b"payload0"
        assert (eval_dir / "lin" / f"{mirror0}.json").exists()

        # Case 2: keep_final_codes=True still unlinks intermediate step -2000.
        code2k = "pa-runA-2000"
        (eval_dir / "codes" / f"{code2k}.pt").write_bytes(b"payload2k")
        worker._finalize_code_files(code2k, eval_dir, [], True)
        assert not (eval_dir / "codes" / f"{code2k}.pt").exists()

        # Case 3: keep_final_codes=False (default) unlinks -6000 and inith-at-vae.
        for code in ("pa-runA-6000", "inith-at-vae-runA"):
            p = eval_dir / "codes" / f"{code}.pt"
            p.write_bytes(b"payload")
            worker._finalize_code_files(code, eval_dir, [], False)
            assert not p.exists()


class TestJudgeV2:
    @pytest.mark.parametrize("eval_set", ["val", "test"])
    def test_passes_non_pca_even_when_losing_to_pca(self, tmp_path, eval_set):
        root, ref = _setup_v2_workspace(tmp_path)
        res = judge_v2.judge(root, ref, eval_set=eval_set, gru_layers=2)
        run = res["runs"][0]

        # Sanity: PCA really is much better than PA on every screening & pillar metric.
        assert res["pca"]["lin"]["fut_copy"] < run["pa"][6000]["fut_copy"]
        assert (
            res["pca"]["pillars"]["p1_fut"]["copy"]
            < run["pillars"]["pa_final"]["p1_fut"]["copy"]
        )
        assert (
            res["pca"]["pillars"]["p3_now"]["copy"]
            < run["pillars"]["pa_final"]["p3_now"]["copy"]
        )

        # Non-PCA gates must PASS because PA@6000 beats VAE@6000, init-h, init-h@vae.
        assert run["passed_screen"] is True
        assert run["screen_reasons"] == []
        assert run["passed_3pillar"] is True
        assert run["pillar_reasons"] == []
        assert res["passed_screen_runs"] == ["v2-peri-gs-t8"]
        assert res["passed_3pillar_runs"] == ["v2-peri-gs-t8"]

    @pytest.mark.parametrize(
        ("override", "expected_reason"),
        [
            ({"vae_final_lin": (-0.55, -0.20, -0.43, -0.19)}, "<=vae:fut_copy"),
            ({"pa_0_lin": (-0.40, -0.30, -0.38, -0.14)}, "<=init-h:fut_clim"),
            ({"ctrl_lin": (-0.44, -0.19, -0.52, -0.18)}, "<=init-h@vae:past_copy"),
            ({"pa_2000_lin": (-0.52, -0.25, -0.48, -0.24)}, "degraded:fut_copy"),
            ({"used": 0}, "used<=0"),
            ({"rank": 1.0}, "rank<=1"),
        ],
    )
    def test_screen_fails_when_losing_to_control_or_guard(
        self, tmp_path, override, expected_reason
    ):
        root, ref = _setup_v2_workspace(tmp_path, **override)
        res = judge_v2.judge(root, ref, eval_set="val", gru_layers=2)
        run = res["runs"][0]
        assert run["passed_screen"] is False
        assert expected_reason in run["screen_reasons"]

    @pytest.mark.parametrize(
        ("override", "expected_reason"),
        [
            ({"vae_final_p1": (-0.60, -0.22)}, "<=vae:p1_fut:copy"),
            ({"init_h_p2": (-0.41, -0.35)}, "<=init-h:p2_past:clim"),
            ({"ctrl_p3": (-0.65, -0.34)}, "<=init-h@vae:p3_now:copy"),
            ({"vae_final_p3": (-0.50, -0.50)}, "<=vae:p3_now:clim"),
        ],
    )
    def test_3pillar_fails_when_losing_to_any_control(
        self, tmp_path, override, expected_reason
    ):
        root, ref = _setup_v2_workspace(tmp_path, **override)
        res = judge_v2.judge(root, ref, eval_set="val", gru_layers=2)
        run = res["runs"][0]
        assert run["passed_screen"] is True
        assert run["passed_3pillar"] is False
        assert expected_reason in run["pillar_reasons"]

    def test_now_spatial_geometric_mean_oracle_and_temporal_separation(self, tmp_path):
        eval_dir = tmp_path / "eval"
        # Spatial copy ratios: 0.25, 0.5, 0.5, 1.0 -> geometric mean = 0.5 -> log(0.5)
        # Spatial clim ratios: 0.5, 0.5, 0.5, 0.5  -> geometric mean = 0.5 -> log(0.5)
        # Temporal ratios are deliberately far away (0.9, 0.9) and must not mix in.
        _write_json(
            eval_dir / "now" / "probe.json",
            _now_rows(
                spatial_copy=(
                    math.log(0.25),
                    math.log(0.5),
                    math.log(0.5),
                    math.log(1.0),
                ),
                spatial_clim=(math.log(0.5),) * 4,
                temporal_copy=(math.log(0.9), math.log(0.9)),
                temporal_clim=(math.log(0.8), math.log(0.8)),
            ),
        )
        got = judge_v2._now_score(eval_dir, "probe")
        assert got is not None
        assert got["spatial"]["copy"] == pytest.approx(math.log(0.5))
        assert got["spatial"]["clim"] == pytest.approx(math.log(0.5))
        assert got["temporal"]["copy"] == pytest.approx(math.log(0.9))
        assert got["temporal"]["clim"] == pytest.approx(math.log(0.8))

    def test_missing_pillars_marks_3pillar_incomplete_and_cli_runs(
        self, tmp_path, capsys
    ):
        root, ref = _setup_v2_workspace(
            tmp_path,
            pa_final_p1=None,
            pa_final_p2=None,
            pa_final_p3=None,
        )
        out_json = tmp_path / "summary.json"
        judge_v2.main(
            [
                "--root",
                str(root),
                "--ref",
                str(ref),
                "--set",
                "val",
                "--gru-layers",
                "2",
                "--out",
                str(out_json),
            ]
        )
        captured = capsys.readouterr().out
        assert "v2-peri-gs-t8" in captured
        assert "—" in captured
        saved = json.loads(out_json.read_text())
        assert saved["runs"][0]["passed_screen"] is True
        assert saved["runs"][0]["passed_3pillar"] is False
        assert saved["runs"][0]["pillar_reasons"] == ["incomplete"]


def _make_run_ckpts(root: Path, name: str, steps: int = 6000, batch: int = 128) -> None:
    ckpt_dir = root / "runs" / name / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / worker._ckpt_name(0, batch)).write_bytes(b"ck0")
    (ckpt_dir / worker._ckpt_name(steps, batch)).write_bytes(b"ckf")


class TestEvalV2Pillars:
    def test_build_tasks_filters_ready_runs_and_expands_all_pillars(self, tmp_path):
        root = tmp_path / "exp"
        specs = [
            {
                "name": "run-done",
                "shape": "t8c8",
                "arm": "Gs",
                "lr": "1e-3",
                "steps": 6000,
                "batch": 128,
                "seed": 0,
                "extra_args": ["--norm", "peri"],
                "program": "exp.vision.pa",
                "eval_fn": "exp.vision.pa:h_fn",
            },
            {
                "name": "run-ckpt",
                "shape": "t8c8",
                "arm": "Gs",
                "lr": "1e-3",
                "steps": 6000,
                "batch": 128,
                "seed": 0,
                "extra_args": ["--norm", "hybrid"],
                "program": "exp.vision.pa",
                "eval_fn": "exp.vision.pa:h_fn",
            },
            {
                "name": "run-pending",
                "shape": "t8c8",
                "arm": "Gs",
                "lr": "1e-3",
                "steps": 6000,
                "batch": 128,
                "seed": 0,
                "extra_args": ["--norm", "pre"],
                "program": "exp.vision.pa",
                "eval_fn": "exp.vision.pa:h_fn",
            },
        ]
        _write_json(root / "spec.json", specs)
        _make_run_ckpts(root, "run-done")
        _write_json(root / "state" / "train-done" / "run-done.json", {"rc": 0})
        _make_run_ckpts(root, "run-ckpt")
        # run-pending only has step 0 checkpoint (neither train-done nor 76800.0.pt).
        pending_ckpt = root / "runs" / "run-pending" / "ckpt" / "00000.0.pt"
        pending_ckpt.parent.mkdir(parents=True, exist_ok=True)
        pending_ckpt.write_bytes(b"ck0")

        tasks = eval_v2_pillars.build_tasks(root, layers=(2, 3), seed=0)
        assert all("run-pending" not in t.code for t in tasks)

        gru_tasks = [t for t in tasks if t.kind == "gru"]
        now_tasks = [t for t in tasks if t.kind == "now"]
        # 2 ready runs * 4 codes * 2 layers * 2 dirs = 32 gru tasks; 2 * 4 = 8 now tasks.
        assert len(gru_tasks) == 32
        assert len(now_tasks) == 8

        by_now_code = {t.code: t for t in now_tasks}
        ck0_done = str(root / "runs" / "run-done" / "ckpt" / "00000.0.pt")
        ckf_done = str(root / "runs" / "run-done" / "ckpt" / "76800.0.pt")
        assert by_now_code["pa-run-done-6000"].fn == "exp.vision.pa:h_halves"
        assert by_now_code["pa-run-done-6000"].ckpt_arg == ckf_done
        assert by_now_code["pa-run-done-0"].fn == "exp.vision.pa:h_halves"
        assert by_now_code["pa-run-done-0"].ckpt_arg == ck0_done
        assert by_now_code["vae-run-done-6000"].fn == "exp.vision.pa:vae_halves"
        assert by_now_code["vae-run-done-6000"].ckpt_arg == ckf_done
        assert by_now_code["inith-at-vae-run-done"].fn == "exp.vision.pa:h_halves"
        assert by_now_code["inith-at-vae-run-done"].ckpt_arg == f"{ck0_done},{ckf_done}"

    def test_step0_dedup_and_skip_behavior(self, tmp_path):
        root = tmp_path / "exp"
        specs = [
            {
                "name": "run-a",
                "shape": "t8c8",
                "arm": "Gs",
                "lr": "1e-3",
                "extra_args": ["--norm", "peri", "--pa-lr", "3e-4"],
            },
            {
                "name": "run-b",
                "shape": "t8c8",
                "arm": "Gs",
                "lr": "1e-3",
                "extra_args": ["--norm", "peri", "--pa-lr", "1e-4"],
            },
        ]
        _write_json(root / "spec.json", specs)
        _make_run_ckpts(root, "run-a")
        _make_run_ckpts(root, "run-b")

        tasks = eval_v2_pillars.build_tasks(root, layers=(2,), seed=0)
        gru_step0 = [t for t in tasks if t.kind == "gru" and t.code.endswith("-0")]
        now_step0 = [t for t in tasks if t.kind == "now" and t.code.endswith("-0")]
        # Deduped: 1 future + 1 past for L2, and 1 now task.
        assert len(gru_step0) == 2
        assert len(now_step0) == 1
        assert gru_step0[0].mirrors == ("pa-run-a-0", "pa-run-b-0")
        assert now_step0[0].mirrors == ("pa-run-a-0", "pa-run-b-0")

        # Partial existence (only run-a) does NOT skip the deduped task.
        eval_dir = root / "eval"
        _write_json(
            eval_v2_pillars.gru_output_path(eval_dir, "pa-run-a-0", 2, "future", 0),
            [],
        )
        _write_json(eval_v2_pillars.now_output_path(eval_dir, "pa-run-a-0"), [])
        tasks_partial = eval_v2_pillars.build_tasks(root, layers=(2,), seed=0)
        assert any(
            t.kind == "gru" and t.code == "pa-run-a-0" and t.direction == "future"
            for t in tasks_partial
        )
        assert any(t.kind == "now" and t.code == "pa-run-a-0" for t in tasks_partial)

        # Once both mirrors exist (and another non-step0 code exists), they are skipped.
        _write_json(
            eval_v2_pillars.gru_output_path(eval_dir, "pa-run-b-0", 2, "future", 0),
            [],
        )
        _write_json(eval_v2_pillars.now_output_path(eval_dir, "pa-run-b-0"), [])
        _write_json(
            eval_v2_pillars.gru_output_path(eval_dir, "pa-run-a-6000", 2, "past", 0),
            [],
        )
        _write_json(eval_v2_pillars.now_output_path(eval_dir, "vae-run-a-6000"), [])

        tasks_after = eval_v2_pillars.build_tasks(root, layers=(2,), seed=0)
        ids_after = {t.task_id for t in tasks_after}
        assert "gru__pa-run-a-0__L2-future-s0" not in ids_after
        assert "now__pa-run-a-0" not in ids_after
        assert "gru__pa-run-a-6000__L2-past-s0" not in ids_after
        assert "now__vae-run-a-6000" not in ids_after
        assert "gru__pa-run-a-0__L2-past-s0" in ids_after

    def test_cli_command_builders_and_clean_env(self, tmp_path):
        eval_dir = tmp_path / "eval"
        gru_task = eval_v2_pillars.PillarTask(
            task_id="gru__pa-r1-6000__L2-future-s0",
            kind="gru",
            code="pa-r1-6000",
            fn="exp.vision.pa:h_fn",
            ckpt_arg="/tmp/ckf.pt",
            layers=2,
            direction="future",
            seed=0,
        )
        enc_cmd = eval_v2_pillars.build_encode_cmd(
            gru_task,
            eval_dir,
            conf="/c",
            sets="/s",
            data_version="5e80d07769f5",
            python_exe="python",
        )
        assert enc_cmd == [
            "python",
            "-m",
            "exp.vision.fnd_dyn",
            "encode",
            "--config",
            "/c",
            "--sets",
            "/s",
            "--out",
            str(eval_dir),
            "--device",
            "cuda",
            "--places",
            "pa-r1-6000",
            "exp.vision.pa:h_fn",
            "/tmp/ckf.pt",
            "--pca",
            "--hires-data",
            "5e80d07769f5",
        ]

        gru_cmd = eval_v2_pillars.build_gru_cmd(gru_task, eval_dir, python_exe="python")
        assert gru_cmd == [
            "python",
            "-m",
            "exp.vision.fnd_dyn",
            "gru",
            "--out",
            str(eval_dir),
            "--code",
            "pa-r1-6000",
            "--layers",
            "2",
            "--dir",
            "future",
            "--seed",
            "0",
            "--device",
            "cuda",
        ]

        now_task = eval_v2_pillars.PillarTask(
            task_id="now__inith-at-vae-r1",
            kind="now",
            code="inith-at-vae-r1",
            fn="exp.vision.pa:h_halves",
            ckpt_arg="/tmp/ck0.pt,/tmp/ckf.pt",
        )
        now_cmd = eval_v2_pillars.build_now_cmd(
            now_task,
            eval_dir,
            conf="/c",
            sets="/s",
            data_version="5e80d07769f5",
            python_exe="python",
        )
        assert now_cmd == [
            "python",
            "-m",
            "exp.vision.fnd_guard",
            "now",
            "--config",
            "/c",
            "--sets",
            "/s",
            "--out",
            str(eval_dir),
            "--device",
            "cuda",
            "--places",
            "inith-at-vae-r1",
            "exp.vision.pa:h_halves",
            "/tmp/ck0.pt,/tmp/ckf.pt",
            "--pca",
            "--hires-data",
            "5e80d07769f5",
        ]
        assert (
            eval_v2_pillars.now_output_path(eval_dir, now_task.code)
            == eval_dir / "now" / "inith-at-vae-r1.json"
        )

        env = worker._clean_env("0", "pil-test", "/data/test")
        assert env["CUDA_VISIBLE_DEVICES"] == "0"
        assert env["MUJOU_EXP_DATA"] == "/data/test"
        assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert env["OMP_NUM_THREADS"] == "1"
        assert env["MKL_NUM_THREADS"] == "1"
        assert env["OPENBLAS_NUM_THREADS"] == "1"

    def test_worker_encodes_missing_codes_mirrors_step0_and_exits(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / "exp"
        specs = [
            {
                "name": "run-a",
                "shape": "t8c8",
                "arm": "Gs",
                "lr": "1e-3",
                "extra_args": ["--norm", "peri", "--pa-lr", "3e-4"],
            },
            {
                "name": "run-b",
                "shape": "t8c8",
                "arm": "Gs",
                "lr": "1e-3",
                "extra_args": ["--norm", "peri", "--pa-lr", "1e-4"],
            },
        ]
        _write_json(root / "spec.json", specs)
        _make_run_ckpts(root, "run-a")
        _make_run_ckpts(root, "run-b")

        eval_dir = root / "eval"
        # Pre-populate codes for pa-run-a-6000 only so encode is skipped for it.
        (eval_dir / "codes").mkdir(parents=True, exist_ok=True)
        (eval_dir / "codes" / "pa-run-a-6000.pt").write_bytes(b"preencoded")

        recorded: list[tuple[list[str], dict[str, str]]] = []

        class _Proc:
            returncode = 0

        def fake_run(cmd, *, env, stdout, stderr, check=False):
            recorded.append((list(cmd), dict(env)))
            mod = cmd[2]
            subcmd = cmd[3]
            if mod == "exp.vision.fnd_dyn" and subcmd == "encode":
                code = cmd[cmd.index("--places") + 1]
                out_p = Path(cmd[cmd.index("--out") + 1])
                _p = out_p / "codes" / f"{code}.pt"
                _p.parent.mkdir(parents=True, exist_ok=True)
                _p.write_bytes(b"encoded")
            elif mod == "exp.vision.fnd_dyn" and subcmd == "gru":
                out_p = Path(cmd[cmd.index("--out") + 1])
                code = cmd[cmd.index("--code") + 1]
                layers = int(cmd[cmd.index("--layers") + 1])
                direction = cmd[cmd.index("--dir") + 1]
                seed = int(cmd[cmd.index("--seed") + 1])
                _write_json(
                    eval_v2_pillars.gru_output_path(
                        out_p, code, layers, direction, seed
                    ),
                    [{"part": "gru"}],
                )
            elif mod == "exp.vision.fnd_guard" and subcmd == "now":
                out_p = Path(cmd[cmd.index("--out") + 1])
                code = cmd[cmd.index("--places") + 1]
                _write_json(
                    eval_v2_pillars.now_output_path(out_p, code),
                    [{"part": "half"}],
                )
            return _Proc()

        monkeypatch.setattr(eval_v2_pillars.subprocess, "run", fake_run)

        eval_v2_pillars.main(
            [
                "--root",
                str(root),
                "--host",
                "std-00",
                "--gpu",
                "0",
                "--layers",
                "2",
                "--seed",
                "0",
                "--conf",
                "/c",
                "--sets",
                "/s",
                "--data-version",
                "5e80d07769f5",
                "--data-root",
                "/data/local",
            ]
        )

        # pa-run-a-6000 already had codes/*.pt so encode must NOT run for it.
        encode_codes = [
            cmd[cmd.index("--places") + 1]
            for cmd, _ in recorded
            if cmd[2] == "exp.vision.fnd_dyn" and cmd[3] == "encode"
        ]
        assert "pa-run-a-6000" not in encode_codes
        # Other codes were encoded once each (step-0 deduped).
        assert len(encode_codes) == len(set(encode_codes)) == 6

        # Step-0 mirror run-b received copies of both gru and now JSONs.
        assert eval_v2_pillars.gru_output_path(
            eval_dir, "pa-run-b-0", 2, "future", 0
        ).exists()
        assert eval_v2_pillars.gru_output_path(
            eval_dir, "pa-run-b-0", 2, "past", 0
        ).exists()
        assert eval_v2_pillars.now_output_path(eval_dir, "pa-run-b-0").exists()

        # Verify env propagation.
        assert all(
            env["CUDA_VISIBLE_DEVICES"] == "0"
            and env["MUJOU_EXP_DATA"] == "/data/local"
            and env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
            for _, env in recorded
        )

        # Second worker invocation finds zero tasks and exits without running commands.
        recorded.clear()
        eval_v2_pillars.main(
            [
                "--root",
                str(root),
                "--host",
                "std-01",
                "--gpu",
                "0",
                "--layers",
                "2",
            ]
        )
        assert recorded == []
        assert (root / "state" / "workers" / "std-01-gpu0-pillars.json").exists()


class TestV2S4Specs:
    def test_v2s4_specs_and_step0_key(self):
        specs = worker.v2s4_specs()
        assert [s.name for s in specs] == [
            "v2s4-pc-mt-bf16",
            "v2s4-pc-tf32",
            "v2s4-bp-mt-fp32",
            "v2s4-bp-mt-bf16",
            "v2s4-bp-tf32",
        ]
        assert all(s.shape == "t8c8" and s.arm == "G2" for s in specs)
        by_name = {s.name: s for s in specs}
        # Pure precision change shares step-0 key; --enc-mask-token creates distinct key.
        assert worker._step0_key(by_name["v2s4-pc-mt-bf16"], "pa") != worker._step0_key(
            by_name["v2s4-pc-tf32"], "pa"
        )
        assert worker._step0_key(by_name["v2s4-bp-mt-fp32"], "pa") == worker._step0_key(
            by_name["v2s4-bp-mt-bf16"], "pa"
        )
        assert worker._step0_key(by_name["v2s4-bp-mt-fp32"], "pa") != worker._step0_key(
            by_name["v2s4-bp-tf32"], "pa"
        )
        env = worker._clean_env("0", "t", "/tmp/data")
        assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


class TestV2S5Specs:
    def test_v2s5_specs_and_step0_keys(self):
        specs = worker.v2s5_specs()
        assert [s.name for s in specs] == [
            "v2s5-bp-g1b-b32mb16",
            "v2s5-bp-h631-b32",
            "v2s5-pc-l304-b32",
            "v2s5-bp-l304-b32",
            "v2s5-bp-b87-b64",
        ]
        by_name = {s.name: s for s in specs}
        for s in specs:
            assert s.shape == "t8c8" and s.arm == "G2"
            assert "--compile" in s.extra_args
            assert "--enc-mask-token" in s.extra_args
            assert worker._opt_arg(s.extra_args, "--precision") == "bf16"
        assert by_name["v2s5-bp-g1b-b32mb16"].min_vram_gb == 20
        assert by_name["v2s5-bp-l304-b32"].steps == 12000
        assert by_name["v2s5-bp-b87-b64"].steps == 12000
        # Different encoder sizes and programs produce distinct step-0 PA keys.
        pa_keys = {worker._step0_key(s, "pa") for s in specs}
        assert len(pa_keys) == 5

    def test_dynamic_ckpt_steps_eval_tasks_and_keep_code(self, tmp_path):
        root = tmp_path / "w5"
        worker.main(["init", "--root", str(root), "--preset", "v2s5"])
        specs = worker._load_specs(root)
        assert any(s.min_vram_gb == 20 for s in specs)
        assert worker._should_keep_code("pa-v2s5-bp-l304-b32-12000", specs)
        assert not worker._should_keep_code("pa-v2s5-bp-l304-b32-2000", specs)

        # Populate checkpoints + val steps for the 12000-step run; verify 12000, 10000,
        # 6000, 2000 are queued (in descending order) and 4000/1000 are NOT expected.
        sp_12k = next(s for s in specs if s.name == "v2s5-bp-l304-b32")
        rdir = root / "runs" / sp_12k.name
        (rdir / "ckpt").mkdir(parents=True)
        for st in (0, 2000, 6000, 10000, 12000):
            (rdir / "ckpt" / worker._ckpt_name(st, sp_12k.batch)).write_text("x")
        (rdir / "val.jsonl").write_text(
            "\n".join(json.dumps({"step": st}) for st in (0, 2000, 6000, 10000, 12000))
            + "\n"
        )
        tasks = worker._eval_tasks(root, [sp_12k], "big")
        codes = [t[0] for t in tasks]
        assert codes[:5] == [
            f"pa-{sp_12k.name}-0",
            f"pa-{sp_12k.name}-12000",
            f"pa-{sp_12k.name}-10000",
            f"pa-{sp_12k.name}-6000",
            f"pa-{sp_12k.name}-2000",
        ]
        assert f"inith-at-vae-{sp_12k.name}" in codes
        assert not worker._all_done(root, [sp_12k])

    def test_run_train_does_not_duplicate_micro_batch(self, tmp_path, monkeypatch):
        sp = next(s for s in worker.v2s5_specs() if s.name == "v2s5-bp-g1b-b32mb16")
        seen_cmds: list[list[str]] = []

        def fake_run(cmd, env=None, stdout=None, stderr=None):
            seen_cmds.append(list(cmd))

            class _Res:
                returncode = 0

            return _Res()

        monkeypatch.setattr(worker.subprocess, "run", fake_run)
        rc = worker._run_train(
            sp, tmp_path, "0", micro_batch=8, data_version="dv", data_root="/d",
            worker_id="w0",
        )  # fmt: skip
        assert rc == 0
        assert seen_cmds[0].count("--micro-batch") == 1

    def test_big_worker_skips_high_vram_eval_on_smaller_gpu(
        self, tmp_path, monkeypatch
    ):
        specs = [
            next(s for s in worker.v2s5_specs() if s.name == "v2s5-bp-g1b-b32mb16"),
            next(s for s in worker.v2s5_specs() if s.name == "v2s5-bp-b87-b64"),
        ]
        root = tmp_path / "vram_eval"
        root.mkdir()
        (root / "spec.json").write_text(
            json.dumps(
                [
                    {
                        "name": s.name,
                        "shape": s.shape,
                        "arm": s.arm,
                        "lr": s.lr,
                        "steps": s.steps,
                        "batch": s.batch,
                        "seed": s.seed,
                        "extra_args": list(s.extra_args),
                        "program": s.program,
                        "eval_fn": s.eval_fn,
                        "min_vram_gb": s.min_vram_gb,
                    }
                    for s in specs
                ]
            )
        )
        # Pretend both training runs finished and step-0/final checkpoints exist.
        (root / "state" / "train-done").mkdir(parents=True)
        for s in specs:
            (root / "state" / "train-done" / f"{s.name}.json").write_text("{}")
            ck = root / "runs" / s.name / "ckpt"
            ck.mkdir(parents=True)
            for st in (0, s.steps):
                (ck / worker._ckpt_name(st, s.batch)).write_text("x")
            (root / "runs" / s.name / "val.jsonl").write_text(
                "\n".join(json.dumps({"step": st}) for st in (0, s.steps)) + "\n"
            )

        assert worker._spec_for_code("pa-v2s5-bp-g1b-b32mb16-6000", specs) == specs[0]
        assert (
            worker._spec_for_code("inith-at-vae-v2s5-bp-g1b-b32mb16", specs) == specs[0]
        )

        encoded: list[str] = []

        def fake_eval_gpu(code, fn, ckpt_arg, r, gpu, conf, sets, dv, dr):
            encoded.append(code)
            return 0

        def fake_cpu_post(code, eval_dir, env, mirrors, keep_final, sp):
            for c in (code, *mirrors):
                for sub in ("lin", "content"):
                    p = eval_dir / sub / f"{c}.json"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("{}")
            return code, 0

        monkeypatch.setattr(worker, "_gpu_vram_gb", lambda gpu: 16.0)
        monkeypatch.setattr(worker, "_run_eval_gpu", fake_eval_gpu)
        monkeypatch.setattr(worker, "_run_cpu_post", fake_cpu_post)

        # Write STOP once all b87 tasks are claimed (or on sleep after skipping g1b).
        def stop_on_sleep(_sec):
            (root / "STOP").write_text("")

        monkeypatch.setattr(worker.time, "sleep", stop_on_sleep)
        worker.main(
            [
                "run",
                "--root",
                str(root),
                "--host",
                "mini-00",
                "--gpu",
                "0",
                "--role",
                "big",
                "--poll",
                "0.01",
            ]
        )
        assert encoded
        assert all("v2s5-bp-g1b-b32mb16" not in c for c in encoded)
        assert any("v2s5-bp-b87-b64" in c for c in encoded)


class TestV2S6Specs:
    def test_v2s6_specs_and_judge_intermediate_long_ckpt(self, tmp_path):
        specs = worker.v2s6_specs()
        assert [s.name for s in specs] == [
            "v2s6-bp-g1b-20k",
            "v2s6-bp-l304-50k",
            "v2s6-bp-b87-60k",
            "v2s6-bp-s512-60k",
            "v2s6-pc-s512-30k",
        ]
        for s in specs:
            assert s.shape == "t8c8" and s.arm == "G2"
            assert 20000 <= s.steps <= 60000
            assert "--compile" in s.extra_args
            assert "--enc-mask-token" in s.extra_args
            assert worker._opt_arg(s.extra_args, "--precision") == "bf16"
        assert specs[0].batch == 32
        assert specs[0].min_vram_gb == 20
        assert worker._opt_arg(specs[0].extra_args, "--micro-batch") == "16"
        assert len({worker._step0_key(s, "pa") for s in specs}) == 5

        # judge_v2 extracts intermediate LONG_CKPT steps for 60k-step runs.
        root = tmp_path / "j6"
        eval_dir = root / "eval"
        sp = specs[3]  # 60k
        _write_json(
            root / "spec.json",
            [
                {
                    "name": sp.name,
                    "shape": sp.shape,
                    "arm": sp.arm,
                    "lr": sp.lr,
                    "steps": sp.steps,
                    "batch": sp.batch,
                    "seed": sp.seed,
                    "extra_args": list(sp.extra_args),
                    "program": sp.program,
                    "eval_fn": sp.eval_fn,
                }
            ],
        )
        ref_dir = tmp_path / "ref"
        _write_json(ref_dir / "content" / "pca.json", _content_rows(1.0))

        def _write_lin_cnt(code: str, fut_clim: float) -> None:
            _write_json(
                eval_dir / "lin" / f"{code}.json",
                _lin_rows(fut_clim - 0.1, fut_clim, fut_clim - 0.1, fut_clim),
            )
            _write_json(eval_dir / "content" / f"{code}.json", _content_rows(1.5))

        for k, sc in (
            (0, -0.32),
            (2000, -0.45),
            (6000, -0.51),
            (10000, -0.54),
            (20000, -0.57),
            (40000, -0.59),
            (60000, -0.61),
        ):
            _write_lin_cnt(f"pa-{sp.name}-{k}", sc)
            _write_lin_cnt(f"vae-{sp.name}-{k}", -0.31)
        _write_lin_cnt(f"inith-at-vae-{sp.name}", -0.30)

        val_lines = "\n".join(
            json.dumps({"step": k, "used": 8, "rank": 15.0})
            for k in (0, 2000, 6000, 10000, 20000, 40000, 60000)
        )
        rdir = root / "runs" / sp.name
        rdir.mkdir(parents=True)
        (rdir / "val.jsonl").write_text(val_lines + "\n")

        res = judge_v2.judge(root, ref_dir, eval_set="zurich", gru_layers=2)
        pa_scores = res["runs"][0]["pa"]
        for expected_step in (0, 2000, 6000, 10000, 20000, 40000, 60000):
            assert pa_scores[expected_step] is not None
        assert math.isclose(pa_scores[10000]["fut_clim"], -0.54, rel_tol=1e-6)
        assert math.isclose(pa_scores[60000]["fut_clim"], -0.61, rel_tol=1e-6)
