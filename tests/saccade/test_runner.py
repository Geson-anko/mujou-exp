"""Tests for ``exp.saccade.runner``: fleet contract, bit-exact stop+resume, and GIL check."""

import json
import sysconfig
from pathlib import Path
from typing import Any, override

import pytest
import torch

from exp.lib.rundir import EnvError, Exit, verify_manifest
from exp.saccade import runner
from exp.saccade.compose import compose, to_dict
from exp.saccade.program import SaccadeProgram


@pytest.fixture(autouse=True)
def _no_import_dynamo_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Earlier tests in the same pytest session may have imported torchvision/torch._dynamo."""
    monkeypatch.setattr(runner, "assert_free_threaded", lambda where: None)


def _write_tiny_job(run_dir: Path, *extra: str) -> Path:
    conf = compose(["+experiment=tiny", *extra])
    run_dir.mkdir(parents=True, exist_ok=True)
    job = {
        "run_id": "saccade-tiny-s0",
        "group": "g0",
        "program": "saccade",
        "config": to_dict(conf),
        "code": {"snap": "x"},
    }
    path = run_dir / "job.json"
    path.write_text(json.dumps(job))
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class TestRunnerContractAndBitExactResume:
    def test_complete_run_writes_all_contract_artifacts(self, tmp_path: Path) -> None:
        job = _write_tiny_job(
            tmp_path / "run",
            "phase=confirm",
            "+measure.criteria.val_rel=1e6",
            "+measure.criteria.pa_val_rel=1e6",
        )
        rc = runner.run(SaccadeProgram(), job, attempt=1)
        assert rc == Exit.OK

        r = job.parent
        stream = _read_jsonl(r / "stream.jsonl")
        evals = _read_jsonl(r / "evals.jsonl")
        assert len(stream) == 4  # duration=1.6, log_every=0.4
        assert any(row["split"] == "val" for row in evals)
        assert any(row["split"] == "test" for row in evals)
        assert (r / "ckpt" / "00000.0.pt").is_file()
        assert (r / "ckpt" / "00000.8.pt").is_file()
        assert (r / "ckpt" / "00001.6.pt").is_file()
        assert (r / "viz" / "00000.8" / "recon.png").is_file()

        result = json.loads((r / "result.json").read_text())
        assert result["status"] == "completed"
        assert result["criteria"]["val_rel"]["pass"] is True
        assert result["objective"] == result["final"]["val"]["objective"]
        assert json.loads((r / "status.json").read_text())["state"] == "completed"
        assert not (r / "resume").exists()
        for name in (
            "CODE.json",
            "code.diff",
            "config.yaml",
            "provenance/attempt-1.json",
        ):
            assert (r / name).exists()
        verify_manifest(r)

    @pytest.mark.parametrize("learner", ["bp", "pc-alm"])
    def test_stop_and_resume_is_bit_identical_to_uninterrupted_run(
        self, tmp_path: Path, learner: str
    ) -> None:
        extra = (f"model.learner={learner}", "ctl.resume_every=0.8")
        whole = _write_tiny_job(tmp_path / "whole", *extra)
        assert runner.run(SaccadeProgram(), whole, attempt=1) == Exit.OK

        cut = _write_tiny_job(tmp_path / "cut", *extra)

        class _StopAfter2:
            def __init__(self) -> None:
                self._inner = SaccadeProgram()

            def build(self, conf: Any, run_dir: Path, resume: Any) -> Any:
                built = self._inner.build(conf, run_dir, resume)
                orig_adv = built.advance
                count = 0

                def _adv() -> None:
                    nonlocal count
                    orig_adv()
                    count += 1
                    if count == 2:
                        (run_dir / "stop.request").touch()

                built.advance = _adv  # type: ignore[method-assign]
                return built

        assert runner.run(_StopAfter2(), cut, attempt=1) == Exit.STOPPED
        assert (
            json.loads((cut.parent / "status.json").read_text())["state"] == "stopped"
        )
        assert (cut.parent / "resume" / "latest").is_file()

        (cut.parent / "stop.request").unlink()
        assert runner.run(SaccadeProgram(), cut, attempt=2) == Exit.OK

        for fname in ("evals.jsonl", "stream.jsonl"):
            assert (cut.parent / fname).read_bytes() == (
                whole.parent / fname
            ).read_bytes()

        ckpt_whole = torch.load(
            whole.parent / "ckpt" / "00001.6.pt", map_location="cpu", weights_only=True
        )
        ckpt_cut = torch.load(
            cut.parent / "ckpt" / "00001.6.pt", map_location="cpu", weights_only=True
        )
        for mod_name, state in ckpt_whole["modules"].items():
            for p_name, tensor in state.items():
                assert torch.equal(tensor, ckpt_cut["modules"][mod_name][p_name])

    def test_torch_dynamo_after_import_does_not_falsely_trigger_env_error(
        self, tmp_path: Path
    ) -> None:
        """Importing torchvision.io during build adds torch._dynamo to sys.modules,
        which must NOT raise EnvError as long as sys._is_gil_enabled() stays False."""

        class _ImportsTorchvision(SaccadeProgram):
            @override
            def build(self, conf: Any, run_dir: Path, resume: Any) -> Any:
                import torchvision.io  # noqa: F401

                return super().build(conf, run_dir, resume)

        job = _write_tiny_job(tmp_path / "run")
        assert runner.run(_ImportsTorchvision(), job, attempt=1) == Exit.OK

    def test_assert_gil_disabled_raises_when_gil_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not sysconfig.get_config_var("Py_GIL_DISABLED"):
            pytest.skip("requires free-threaded Python build")
        monkeypatch.setattr(runner.sys, "_is_gil_enabled", lambda: True)
        with pytest.raises(EnvError, match="GIL is enabled"):
            runner._assert_gil_disabled("test")

    def test_compile_model_skips_post_build_gil_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When ``compile_model=True`` (e.g. Triton re-enabling GIL on Linux),
        ``runner.run`` must not falsely fail with ``Exit.ENV`` after ``build()``."""
        if not sysconfig.get_config_var("Py_GIL_DISABLED"):
            pytest.skip("requires free-threaded Python build")

        class _NoopCompileProgram(SaccadeProgram):
            @override
            def build(self, conf: Any, run_dir: Path, resume: Any) -> Any:
                # Simulate Triton enabling GIL inside build() without actually running inductor.
                monkeypatch.setattr(runner.sys, "_is_gil_enabled", lambda: True)
                from dataclasses import replace

                c = replace(conf, model=replace(conf.model, compile_model=False))
                return super().build(c, run_dir, resume)

        job_compiled = _write_tiny_job(
            tmp_path / "compiled", "model.compile_model=true"
        )
        assert runner.run(_NoopCompileProgram(), job_compiled, attempt=1) == Exit.OK

        job_eager = _write_tiny_job(tmp_path / "eager", "model.compile_model=false")
        assert runner.run(_NoopCompileProgram(), job_eager, attempt=1) == Exit.ENV

    def test_schedule_independence_and_divergence_handling(
        self, tmp_path: Path
    ) -> None:
        a = _write_tiny_job(tmp_path / "a", "ctl.log_every=0.4", "ctl.viz_every=0.8")
        b = _write_tiny_job(tmp_path / "b", "ctl.log_every=1.6", "ctl.viz_every=0.0")
        assert runner.run(SaccadeProgram(), a, attempt=1) == Exit.OK
        assert runner.run(SaccadeProgram(), b, attempt=1) == Exit.OK
        assert (a.parent / "evals.jsonl").read_bytes() == (
            b.parent / "evals.jsonl"
        ).read_bytes()

        class _DivergeProgram(SaccadeProgram):
            @override
            def build(self, conf: Any, run_dir: Path, resume: Any) -> Any:
                built = super().build(conf, run_dir, resume)
                built.evaluate = lambda split: {
                    "val_rel": float("nan"),
                    "objective": float("nan"),
                }  # type: ignore[method-assign]
                return built

        div = _write_tiny_job(tmp_path / "div")
        assert runner.run(_DivergeProgram(), div, attempt=1) == Exit.DIVERGED
        res = json.loads((div.parent / "result.json").read_text())
        assert res["status"] == "diverged"
        assert "not finite" in res["reason"]
        verify_manifest(div.parent)
