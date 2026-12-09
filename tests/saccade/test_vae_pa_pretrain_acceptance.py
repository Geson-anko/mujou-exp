"""Black-box acceptance tests for the VAE+PA pretraining & frozen downstream pipeline."""

import ast
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from exp.saccade.compose import compose
from exp.saccade.main import PROGRAMS, load_program
from exp.saccade.pretrain import PretrainProgram, pretrain_schedule_of

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _forbidden_imports_in_file(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text())
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if (
                    alias.name == "torchvision"
                    or alias.name.startswith("torchvision.")
                    or alias.name == "torch.optim"
                    or alias.name.startswith("torch.optim.")
                ):
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            if (
                node.module == "torchvision"
                or node.module.startswith("torchvision.")
                or node.module == "torch.optim"
                or node.module.startswith("torch.optim.")
            ):
                found.append(node.module)
    return found


class TestVaePaPretrainAcceptance:
    def test_ast_forbids_torch_optim_and_torchvision_across_saccade_and_lib(
        self,
    ) -> None:
        saccade_files = sorted((_REPO_ROOT / "exp" / "saccade").glob("*.py"))
        lib_files = [
            _REPO_ROOT / "exp" / "lib" / "optim.py",
            _REPO_ROOT / "exp" / "lib" / "mingru.py",
        ]
        targets = [*saccade_files, *lib_files]
        assert any(p.name == "pretrain.py" for p in saccade_files)
        for py_file in targets:
            assert py_file.is_file()
            bad = _forbidden_imports_in_file(py_file)
            assert bad == [], f"{py_file} has forbidden imports: {bad}"

    @pytest.mark.parametrize(
        "module_name",
        [
            "exp.saccade.pretrain",
            "exp.saccade.program",
            "exp.saccade.world_model",
            "exp.saccade.fovea",
            "exp.saccade.eval",
            "exp.lib.mingru",
        ],
    )
    def test_fresh_subprocess_import_keeps_dynamo_unloaded_and_gil_disabled(
        self, module_name: str
    ) -> None:
        code = "\n".join(
            [
                "import importlib, sys, sysconfig",
                "from exp.lib.provenance import assert_free_threaded",
                f"importlib.import_module({module_name!r})",
                "assert 'torch._dynamo' not in sys.modules, 'torch._dynamo loaded on import'",
                "assert 'torchvision' not in sys.modules, 'torchvision loaded on import'",
                f"assert_free_threaded({module_name!r})",
                "if sysconfig.get_config_var('Py_GIL_DISABLED'):",
                "    assert sys._is_gil_enabled() is False, 'GIL was re-enabled'",
            ]
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
        env["OMP_NUM_THREADS"] = "1"
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=_REPO_ROOT,
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert res.returncode == 0, f"stderr: {res.stderr}\nstdout: {res.stdout}"
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            assert res.returncode == 0

    def test_compose_presets_div2k_train_isolation_and_pretrain_validation_rules(
        self,
    ) -> None:
        assert "pretrain_vae_pa" in PROGRAMS
        assert isinstance(load_program("pretrain_vae_pa"), PretrainProgram)

        # +experiment=pretrain_vae_pa
        pre = compose(["+experiment=pretrain_vae_pa"])
        assert pre.program == "pretrain_vae_pa"
        assert pre.data.source == "lsdir"
        assert pre.data.lsdir.train_split == "train"
        assert pre.data.lsdir.valid_split == "div2k_train"
        assert pre.data.lsdir.held_out == "div2k_train"
        assert pre.data.pretrain_variable_fovea is True
        assert pre.data.static_steps == 1
        assert pre.data.chunk_size == 1
        assert pre.data.batch_size == 64
        assert pre.data.pretrain_k_gaze == 8
        assert pre.optim.pretrain_optim == "adamw"
        sched = pretrain_schedule_of(pre)
        assert sched.units == 50000
        assert sched.seconds == pytest.approx(51.2)

        # +experiment=s3_frozen
        s3 = compose(["+experiment=s3_frozen"])
        assert s3.program == "saccade"
        assert s3.data.source == "lsdir"
        assert s3.data.lsdir.train_split == "train"
        assert s3.data.lsdir.valid_split == "div2k_train"
        assert s3.data.lsdir.held_out == "div2k_train"
        assert s3.model.freeze_vae_pa is True
        assert s3.model.learner == "bp"
        assert s3.model.backbone == "mingru"
        assert s3.model.use_pa is True

        # SaccadeConf validation rules for program == "pretrain_vae_pa"
        for bad_overrides, match in (
            (["model.use_trace=true"], "use_trace"),
            (["model.learner=pc-alm"], "learner"),
            (["model.use_pa=false"], "use_pa"),
            (["data.pretrain_r_min=70.0"], "pretrain_r_min"),
            (["data.pretrain_r_max=95.0"], "pretrain_variable_fovea"),
            (["data.pretrain_big_r_min=80.0"], "pretrain_variable_fovea"),
            (["data.pretrain_big_r_max=100.0"], "pretrain_big_r_min"),
            (["measure.ckpt_every=0.0", "measure.duration=10.0"], "pretrain steps"),
            (["measure.ckpt_every=0.0", "measure.ckpt_times=[10.0]"], "pretrain steps"),
        ):
            with pytest.raises(Exception, match=match):
                compose(["+experiment=pretrain_vae_pa", *bad_overrides])
