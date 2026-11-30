"""Unit tests for VAE -> PA v2 operational tools (``worker.py`` and ``judge_v2.py``)."""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from exp.vision.results.vae_pa import judge_v2, worker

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
