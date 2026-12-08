"""Black-box acceptance tests for the heuristic-free static scaling pipeline."""

import ast
import math
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import Tensor

from exp.lib import ckpt
from exp.lib.png import read_png
from exp.saccade.compose import compose
from exp.saccade.data import (
    DATA_ENV,
    JpegPackReader,
    U8FrameSource,
    lsdir_data_root,
    open_video_source,
)
from exp.saccade.eval import _open_sources_for_eval, evaluate_scene_decoder_oracle
from exp.saccade.prep_lsdir import prepare_lsdir, verify_lsdir_dataset
from exp.saccade.program import SaccadeBuilt, SaccadeProgram


def _save_nonblack_png(path: Path, width: int, height: int, *, seed: int) -> None:
    """Write a deterministic RGB PNG with pixel values bounded away from black."""
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    fx = 1.0 + (seed % 4)
    fy = 1.0 + ((seed * 3) % 4)
    p = float(seed) * 0.7
    r = (135.0 + 70.0 * np.sin(2.0 * np.pi * fx * x + p)).astype(np.uint8)
    g = (135.0 + 70.0 * np.cos(2.0 * np.pi * fy * y + p * 0.5)).astype(np.uint8)
    b = (135.0 + 70.0 * np.sin(2.0 * np.pi * (x + y) + p * 1.3)).astype(np.uint8)
    rgb = np.stack(
        [
            np.broadcast_to(r, (height, width)),
            np.broadcast_to(g, (height, width)),
            np.broadcast_to(b, (height, width)),
        ],
        axis=-1,
    )
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")


def _assert_no_black_borders(frame_chw: Tensor, *, min_edge: int = 20) -> None:
    assert frame_chw.shape == (3, 720, 1280)
    assert frame_chw.dtype == torch.uint8
    assert int(frame_chw[:, :8, :].min()) >= min_edge
    assert int(frame_chw[:, -8:, :].min()) >= min_edge
    assert int(frame_chw[:, :, :8].min()) >= min_edge
    assert int(frame_chw[:, :, -8:].min()) >= min_edge
    assert int(frame_chw.min()) >= min_edge


def _assert_gil_off_and_clean_imports(
    *, had_dynamo: bool, had_torchvision: bool
) -> None:
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        is_gil_enabled = getattr(sys, "_is_gil_enabled")
        assert is_gil_enabled() is False
    forbidden_loaded = [
        name
        for name in sys.modules
        if (
            not had_torchvision
            and (name == "torchvision" or name.startswith("torchvision."))
        )
        or (
            not had_dynamo
            and (name == "torch._dynamo" or name.startswith("torch._dynamo."))
        )
    ]
    assert forbidden_loaded == []

    saccade_dir = Path(__file__).resolve().parents[2] / "exp" / "saccade"
    for py_file in sorted(saccade_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (
                        alias.name == "torchvision"
                        or alias.name.startswith("torchvision.")
                        or alias.name == "torch.optim"
                        or alias.name.startswith("torch.optim.")
                    ), f"{py_file.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not (
                    node.module == "torchvision"
                    or node.module.startswith("torchvision.")
                    or node.module == "torch.optim"
                    or node.module.startswith("torch.optim.")
                ), f"{py_file.name} imports from {node.module}"


def _assert_clean_imports_in_fresh_subprocess(ds_dir: Path) -> None:
    code = "\n".join(
        [
            "import sys, sysconfig",
            "from pathlib import Path",
            "from exp.saccade import data, eval, fovea, optim, pc_net, prep_lsdir, program, stream, world_model",
            f"root = Path({str(ds_dir)!r})",
            "for split in ('train', 'div2k_train', 'valid'):",
            "    src = data.open_video_source(root, split)",
            "    _ = src.read_slice([0])",
            "if sysconfig.get_config_var('Py_GIL_DISABLED'):",
            "    assert sys._is_gil_enabled() is False",
            "bad = [m for m in sys.modules if m == 'torchvision' or m.startswith('torchvision.') or m == 'torch._dynamo' or m.startswith('torch._dynamo.')]",
            "assert bad == [], f'unexpected modules loaded: {bad}'",
        ]
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"stderr: {res.stderr}\nstdout: {res.stdout}"


def _build_synthetic_hr_dataset(
    base: Path, *, out_name: str = "out", valid_seed_offset: int = 0
) -> Path:
    lsdir_src = base / "lsdir" / "train" / "HR"
    div2k_src = base / "div2k"

    lsdir_specs = [
        ("0001000/0000001.png", 1440, 960, 1),  # landscape HR
        ("0001000/0000002.png", 960, 1440, 2),  # portrait HR
        ("0001000/0000003.png", 540, 540, 3),  # small <720p square
        ("0001000/0000004.png", 640, 480, 4),  # small <720p landscape
        ("0001000/0000005.png", 480, 640, 5),  # small <720p portrait
        ("0002000/0001001.png", 1600, 900, 6),  # 16:9 HR
        ("0002000/0001002.png", 800, 1200, 7),  # portrait HR
        ("0002000/0001003.png", 560, 420, 8),  # small <720p
        ("0002000/0001004.png", 1360, 1020, 9),  # 4:3 HR
        ("0002000/0001005.png", 720, 1080, 10),  # portrait HR
    ]
    for rel, w, h, seed in lsdir_specs:
        _save_nonblack_png(lsdir_src / rel, w, h, seed=seed)

    div2k_train_specs = [
        ("0001.png", 1440, 960, 21),
        ("0002.png", 960, 1440, 22),
        ("0003.png", 540, 540, 23),
    ]
    for name, w, h, seed in div2k_train_specs:
        _save_nonblack_png(div2k_src / "DIV2K_train_HR" / name, w, h, seed=seed)

    div2k_valid_specs = [
        ("0801.png", 1440, 960, 41 + valid_seed_offset),
        ("0802.png", 960, 1440, 42 + valid_seed_offset),
        ("0803.png", 540, 540, 43 + valid_seed_offset),
    ]
    for name, w, h, seed in div2k_valid_specs:
        _save_nonblack_png(div2k_src / "DIV2K_valid_HR" / name, w, h, seed=seed)

    return prepare_lsdir(lsdir_src, div2k_src, base / out_name, workers=2)


class TestStaticScalingAcceptance:
    def test_lsdir_prep_verify_readers_no_black_borders_and_gil_off(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        had_dynamo = "torch._dynamo" in sys.modules
        had_torchvision = any(
            m == "torchvision" or m.startswith("torchvision.") for m in sys.modules
        )
        ds_dir = _build_synthetic_hr_dataset(tmp_path)
        hash12 = verify_lsdir_dataset(ds_dir)
        assert ds_dir.name == f"lsdir-720p-{hash12}"

        monkeypatch.setenv(DATA_ENV, str(ds_dir.parent))
        assert lsdir_data_root(ds_dir.name) == ds_dir

        train_src = open_video_source(ds_dir, "train")
        div2k_src = open_video_source(ds_dir, "div2k_train")
        valid_src = open_video_source(ds_dir, "valid")

        assert isinstance(train_src, JpegPackReader)
        assert isinstance(div2k_src, JpegPackReader)
        assert isinstance(valid_src, U8FrameSource)
        assert len(train_src) == 10
        assert len(div2k_src) == 3
        assert len(valid_src) == 3

        for src in (train_src, div2k_src, valid_src):
            sliced = src.read_slice(list(range(len(src))))
            assert sliced.shape == (len(src), 3, 720, 1280)
            for idx, frame in enumerate(src.iter_from(0)):
                assert torch.equal(frame, sliced[idx])
                _assert_no_black_borders(frame)

        _assert_gil_off_and_clean_imports(
            had_dynamo=had_dynamo, had_torchvision=had_torchvision
        )
        _assert_clean_imports_in_fresh_subprocess(ds_dir)

    def test_saccade_program_lsdir_batched_bp_e2e_resume_and_posthoc(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        had_dynamo = "torch._dynamo" in sys.modules
        had_torchvision = any(
            m == "torchvision" or m.startswith("torchvision.") for m in sys.modules
        )
        ds_dir = _build_synthetic_hr_dataset(tmp_path)
        monkeypatch.setenv(DATA_ENV, str(ds_dir.parent))

        conf = compose(
            [
                "+experiment=lsdir_s1",
                "data.source=lsdir",
                f"data.lsdir.data_version={ds_dir.name}",
                "data.batch_size=2",
                "data.glimpse_micro_batch=4",
                "data.static_steps=4",
                "data.chunk_size=4",
                "data.s_max=8",
                "data.lag_sampling=uniform",
                "data.shuffle=true",
                "data.gpu_fovea=true",
                "model.backbone=mingru",
                "model.wm_entry_mlp=true",
                "model.wm_pre_norm=true",
                "model.act_pred_depth=2",
                "model.compile_model=false",
                "model.precision=fp32",
                "model.vae_width=8",
                "model.pa_width=64",
                "model.pa_heads=2",
                "model.pa_depth=2",
                "model.pa_pred_width=32",
                "model.pa_pred_heads=2",
                "model.d_belief=32",
                "model.wm_layers=2",
                "model.wm_entry_channels=8",
                "model.wm_entry_hidden=32",
                "model.act_pred_width=32",
                "model.act_pred_heads=2",
                "measure.eval_n_frames=2",
                "measure.eval_n_queries=2",
                "measure.eval_clip_len=4",
                "measure.eval_depths=[1,2,4]",
                "measure.duration=1.6",
                "measure.every=0.8",
                "measure.ckpt_every=0.8",
                "measure.posthoc_final=true",
                "measure.posthoc_train_clips=10",
                "measure.posthoc_eval_clips=2",
                "measure.posthoc_steps=6",
                "measure.posthoc_batch=4",
                "ctl.log_every=0.8",
                "ctl.resume_every=0.8",
                "ctl.viz_every=0.8",
            ]
        )

        run_dir = tmp_path / "run"
        run_dir.mkdir()
        built = SaccadeProgram().build(conf, run_dir, None)
        assert isinstance(built, SaccadeBuilt)
        try:
            assert built.schedule.units == 2
            built.advance()

            log_row = built.log()
            for key in ("elbo", "nll", "kl", "sq", "pa_loss", "wm_loss", "log_sigma"):
                val = log_row[key]
                assert val is not None and math.isfinite(val)

            val_row = built.evaluate("val")
            assert built.diverged(val_row) is None
            for key in ("val_rel_t1", "val_rel_t2", "val_rel_t4", "val_rel"):
                assert math.isfinite(val_row[key])
            assert val_row["val_rel"] == pytest.approx(val_row["val_rel_t4"])

            viz_dir = run_dir / "viz" / "step1"
            built.visualize(viz_dir)
            recon_png = read_png(viz_dir / "recon.png")
            assert recon_png.ndim == 3 and recon_png.shape[2] == 3

            mujou_state, host_state = built.resume_state()
            ckpt.save_resume(
                run_dir,
                group="acceptance",
                frame=1,
                mujou_state=mujou_state,
                host=host_state,
                offsets={},
            )
            loaded_resume = ckpt.load_resume(run_dir, group="acceptance")
            assert loaded_resume is not None

            resumed_dir = tmp_path / "run_resumed"
            resumed_dir.mkdir()
            resumed = SaccadeProgram().build(conf, resumed_dir, loaded_resume)
            assert isinstance(resumed, SaccadeBuilt)
            try:
                built.advance()
                resumed.advance()

                for name, mod_ref in built.modules().items():
                    mod_res = resumed.modules()[name]
                    for p_ref, p_res in zip(
                        mod_ref.parameters(), mod_res.parameters(), strict=True
                    ):
                        assert torch.equal(p_ref, p_res)

                log_ref = built.log()
                log_res = resumed.log()
                assert log_ref == pytest.approx(log_res, rel=0.0, abs=0.0)
                assert built.evaluate("val") == pytest.approx(
                    resumed.evaluate("val"), rel=0.0, abs=0.0
                )

                final_out = resumed.final()
                assert "posthoc" in final_out
                posthoc = final_out["posthoc"]
                for key in (
                    "fixed_val_rel",
                    "glimpse_mse",
                    "glimpse_val_rel",
                    "scene_mse",
                    "scene_val_rel",
                    "scene_val_rel_t1",
                    "scene_val_rel_t2",
                    "scene_val_rel_t4",
                    "scene_val_rel_internal",
                    "scene_lin_mse",
                    "scene_lin_val_rel",
                    "scene_lin_val_rel_t1",
                    "scene_lin_val_rel_t2",
                    "scene_lin_val_rel_t4",
                    "scene_lin_alpha",
                ):
                    assert key in posthoc and math.isfinite(posthoc[key])

                posthoc_dir = resumed_dir / "posthoc"
                for fname in (
                    "scene_recon.png",
                    "scene_ctx_recon.png",
                    "scene_lin_recon.png",
                    "glimpse_recon.png",
                ):
                    img = read_png(posthoc_dir / fname)
                    assert img.ndim == 3 and img.shape[2] == 3
            finally:
                resumed.close()
        finally:
            built.close()

        _assert_gil_off_and_clean_imports(
            had_dynamo=had_dynamo, had_torchvision=had_torchvision
        )

    def test_evaluate_scene_decoder_oracle_lsdir_and_div2k_valid_isolation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        had_dynamo = "torch._dynamo" in sys.modules
        had_torchvision = any(
            m == "torchvision" or m.startswith("torchvision.") for m in sys.modules
        )
        ds_a = _build_synthetic_hr_dataset(
            tmp_path / "case_a", out_name="data", valid_seed_offset=0
        )
        ds_b = _build_synthetic_hr_dataset(
            tmp_path / "case_b", out_name="data", valid_seed_offset=500
        )

        base_overrides = [
            "+experiment=lsdir_s1",
            "data.source=lsdir",
            "data.static_steps=4",
            "data.chunk_size=4",
            "model.compile_model=false",
            "model.precision=fp32",
            "model.vae_patch=16",
            "model.vae_channels=4",
            "model.vae_width=8",
            "measure.eval_clip_len=4",
            "measure.eval_depths=[1,2,4]",
            "measure.posthoc_train_clips=10",
            "measure.posthoc_eval_clips=3",
            "measure.posthoc_steps=8",
            "measure.posthoc_batch=4",
        ]

        monkeypatch.setenv(DATA_ENV, str(ds_a.parent))
        conf_a = compose([*base_overrides, f"data.lsdir.data_version={ds_a.name}"])
        tr_a, ev_a = _open_sources_for_eval(conf_a)
        res_a = evaluate_scene_decoder_oracle(
            tr_a,
            ev_a,
            conf_a,
            device="cpu",
            out_dir=tmp_path / "oracle_a",
        )

        monkeypatch.setenv(DATA_ENV, str(ds_b.parent))
        conf_b = compose([*base_overrides, f"data.lsdir.data_version={ds_b.name}"])
        tr_b, ev_b = _open_sources_for_eval(conf_b)
        res_b = evaluate_scene_decoder_oracle(
            tr_b,
            ev_b,
            conf_b,
            device="cpu",
            out_dir=tmp_path / "oracle_b",
        )

        for res in (res_a, res_b):
            assert res["oracle_mode"] == "vae"
            expected_grid = conf_a.data.out_size // conf_a.model.vae_patch
            assert (
                res["oracle_feat_dim"]
                == expected_grid * expected_grid * conf_a.model.vae_channels
            )
            assert res["oracle_n_train"] == 10
            assert res["oracle_n_eval"] == 3
            for key in (
                "oracle_scene_mse",
                "oracle_scene_val_rel",
                "oracle_scene_lin_mse",
                "oracle_scene_lin_val_rel",
                "oracle_scene_lin_alpha",
                "oracle_scene_val_rel_internal",
                "oracle_scene_lin_val_rel_internal",
            ):
                assert res[key] is not None and math.isfinite(res[key])

        assert (tmp_path / "oracle_a" / "oracle_summary.json").is_file()
        assert (tmp_path / "oracle_a" / "oracle_scene_recon.png").is_file()
        assert (tmp_path / "oracle_a" / "oracle_scene_lin_recon.png").is_file()

        # DIV2K_valid_HR must never affect normalization, decoder early stopping, or ridge alpha.
        assert res_a["oracle_scene_val_rel_internal"] == pytest.approx(
            res_b["oracle_scene_val_rel_internal"], rel=0.0, abs=0.0
        )
        assert res_a["oracle_scene_lin_val_rel_internal"] == pytest.approx(
            res_b["oracle_scene_lin_val_rel_internal"], rel=0.0, abs=0.0
        )
        assert res_a["oracle_scene_lin_alpha"] == res_b["oracle_scene_lin_alpha"]
        assert res_a["oracle_scene_val_rel"] != pytest.approx(
            res_b["oracle_scene_val_rel"], rel=1e-6, abs=1e-6
        )

        _assert_gil_off_and_clean_imports(
            had_dynamo=had_dynamo, had_torchvision=had_torchvision
        )
