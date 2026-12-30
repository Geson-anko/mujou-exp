"""Tests for ``exp.saccade.main`` CLI entry point and subprocess free-threaded run."""

import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from exp.lib.fleet.jobs import group_of, run_id_of
from exp.lib.rundir import Exit, verify_manifest
from exp.saccade import main, runner

ROOT = Path(__file__).resolve().parents[2]
TINY = ["+experiment=tiny"]


def _clean_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHON_GIL", "OMP_NUM_THREADS")
    }


class TestSubprocessCLI:
    @pytest.mark.parametrize(
        ("learner", "device"),
        [
            ("bp", "cpu"),
            ("pc-alm", "cpu"),
            pytest.param("pc-alm", "cuda", marks=pytest.mark.cuda),
        ],
    )
    def test_local_run_executes_free_threaded_end_to_end(
        self, tmp_path: Path, learner: str, device: str
    ) -> None:
        out = tmp_path / f"run_{learner}"
        overrides = [*TINY, f"model.learner={learner}", f"device={device}"]
        env = _clean_env()
        if device == "cuda":
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, sysconfig\n"
                "from exp.saccade.main import main\n"
                "rc = main()\n"
                "if sysconfig.get_config_var('Py_GIL_DISABLED'):\n"
                "    assert not sys._is_gil_enabled(), 'GIL enabled during run'\n"
                "sys.exit(rc)",
                "--out",
                str(out),
                *overrides,
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == Exit.OK, proc.stderr

        job = json.loads((out / "job.json").read_text())
        group = group_of(
            program="saccade",
            config=job["config"],
            snap=job["code"]["snap"],
            res_class="cpu" if device == "cpu" else "any_gpu",
            entry="exp.saccade.main",
        )
        assert job["group"] == group
        assert job["run_id"] == run_id_of("saccade/tiny", group, 0)
        assert job["entry"] == main.ENTRY == "exp.saccade.main"
        assert job["overrides"] == overrides
        assert json.loads((out / "CODE.json").read_text()) == job["code"]

        prov = json.loads((out / "provenance" / "attempt-1.json").read_text())
        assert prov["env"]["OMP_NUM_THREADS"] == "1"
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            assert prov["gil_enabled"] is False
        assert json.loads((out / "status.json").read_text())["state"] == "completed"
        verify_manifest(out)

    def test_it_imports_no_torch_until_it_runs_a_job(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, exp.saccade.main; print('torch' in sys.modules)",
            ],
            cwd=ROOT,
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "False"


class TestInProcessCLI:
    @pytest.fixture(autouse=True)
    def _no_gil_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(runner, "assert_free_threaded", lambda where: None)
        # Real process state is checked by the CLI subprocess tests.
        monkeypatch.setattr(runner.sys, "_is_gil_enabled", lambda: False)

    def test_worker_job_flag_and_finished_idempotence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        src = tmp_path / "src"
        job = json.loads(main.local_job(TINY, src).read_text())
        run_dir = tmp_path / "runs" / "b" / job["run_id"]
        run_dir.mkdir(parents=True)
        (run_dir / "job.json").write_text(json.dumps({**job, "batch": "b"}))

        assert (
            main.main(["--job", str(run_dir / "job.json"), "--attempt", "2"]) == Exit.OK
        )
        assert (run_dir / "provenance" / "attempt-2.json").is_file()
        assert json.loads((run_dir / "CODE.json").read_text()) == job["code"]

        # Local re-invocation on a completed run returns Exit.OK without rerunning.
        local_out = tmp_path / "local"
        assert main.main([*TINY, "--out", str(local_out)]) == Exit.OK
        before = (local_out / "result.json").read_bytes()
        assert main.main([*TINY, "--out", str(local_out)]) == Exit.OK
        assert (local_out / "result.json").read_bytes() == before
        assert not (local_out / "provenance" / "attempt-2.json").exists()

    def test_refuses_mismatched_job_dir_and_bad_program(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out = tmp_path / "run"
        assert main.main([*TINY, "--out", str(out)]) == Exit.OK
        with pytest.raises(SystemExit) as exc:
            main.main([*TINY, "seed=1", "--out", str(out)])
        assert exc.value.code == 2
        assert "holds the run" in capsys.readouterr().err

        bad_dir = tmp_path / "bad"
        bad_dir.mkdir()
        (bad_dir / "job.json").write_text(json.dumps({"program": "unknown"}))
        assert (
            main.main(["--job", str(bad_dir / "job.json"), "--attempt", "1"])
            == Exit.ERROR
        )
        assert json.loads((bad_dir / "status.json").read_text())["state"] == "failed"

    @pytest.mark.parametrize(
        "argv",
        [
            ["--job", "j.json"],
            ["+experiment=tiny"],
            ["--job", "j.json", "--attempt", "1", "seed=1"],
        ],
    )
    def test_wrong_arguments_exit_with_2(self, argv: list[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main.main(argv)
        assert exc.value.code == 2
