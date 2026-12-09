"""Fleet and local CLI entry point for ``exp/saccade``.

Supports both worker invocation::

    python -m exp.saccade.main --job <run_dir>/job.json --attempt <n>

and local execution::

    python -m exp.saccade.main +experiment=s1 --out /tmp/s1_run

Imports only the standard library at module load time so ``--help`` and entry
checks stay lightweight and never touch ``torch`` until a job is launched.
"""

import argparse
import importlib
import json
import os
import subprocess
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

__all__ = ["ENTRY", "PROGRAMS", "load_program", "local_job", "main"]

PROGRAMS = {
    "saccade": "exp.saccade.program",
    "pretrain_vae_pa": "exp.saccade.pretrain",
}
ENTRY = "exp.saccade.main"
REPO = Path(__file__).resolve().parents[2]
LOCAL_RES = {"cpu": {"class": "cpu", "ram_gb": 2.0, "gpu_mem_gb": 0.0}}


def load_program(name: str) -> Any:
    """Import and return ``PROGRAM`` for ``name``."""
    if name not in PROGRAMS:
        raise ValueError(f"no program {name!r}; expected one of {sorted(PROGRAMS)}")
    return importlib.import_module(PROGRAMS[name]).PROGRAM


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return out.stdout


def _diff(repo: Path, *prefix: str) -> str:
    out = _git(repo, "diff", *prefix, "HEAD")
    untracked = _git(repo, "ls-files", "--others", "--exclude-standard", "-z")
    for name in filter(None, untracked.split("\0")):
        out += subprocess.run(
            ["git", "-C", str(repo), "diff", "--no-index", *prefix]
            + ["--", "/dev/null", name],
            capture_output=True,
            text=True,
        ).stdout
    return out


def _local_code(repo: Path) -> tuple[dict[str, Any], str]:
    try:
        head = _git(repo, "rev-parse", "HEAD").strip()
        status = _git(repo, "status", "--porcelain")
        diff = _diff(repo)
        mujou = repo / "mujou"
        m_head, m_status, m_diff = "unknown", "", ""
        if (mujou / ".git").exists():
            m_head = _git(mujou, "rev-parse", "HEAD").strip()
            m_status = _git(mujou, "status", "--porcelain")
            m_diff = _diff(mujou, "--src-prefix=a/mujou/", "--dst-prefix=b/mujou/")
    except OSError, subprocess.CalledProcessError:
        head, status, diff, m_head, m_status, m_diff = (
            "unknown",
            "",
            "",
            "unknown",
            "",
            "",
        )
    code = {
        "snap": head,
        "base_head": head,
        "dirty": bool(status.strip() or m_status.strip()),
        "mujou_snap": m_head,
        "mujou_pushed": False,
        "envkey": "local",
    }
    return code, diff + m_diff


def local_job(overrides: Sequence[str], out: Path, *, repo: Path = REPO) -> Path:
    """Compose ``overrides`` and write a fleet-compatible ``job.json`` under ``out``."""
    from exp.lib.fleet.jobs import make_job
    from exp.saccade.compose import compose, to_dict

    config = to_dict(compose(overrides))
    code, diff = _local_code(repo)
    res = (
        LOCAL_RES["cpu"]
        if config["device"] == "cpu"
        else {"class": "any_gpu", "ram_gb": 2.0, "gpu_mem_gb": 2.0}
    )
    job = make_job(
        batch="local",
        config=config,
        overrides=overrides,
        code=code,
        res=res,
        entry=ENTRY,
    )
    path = out / "job.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("run_id") != job["run_id"]:
            raise FileExistsError(
                f"{out} holds the run {old.get('run_id')!r}, not {job['run_id']!r}"
            )
        return path
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty and has no job.json")
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job, indent=2) + "\n")
    (out / "CODE.json").write_text(json.dumps(code, indent=2) + "\n")
    (out / "code.diff").write_text(diff)
    return path


def _attempt(run_dir: Path) -> int:
    done = [
        int(p.stem.removeprefix("attempt-"))
        for p in (run_dir / "provenance").glob("attempt-*.json")
    ]
    return max(done, default=0) + 1


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the job through ``exp.saccade.runner.run``."""
    ap = argparse.ArgumentParser(
        prog="python -m exp.saccade.main",
        description="Run a saccade fleet job (--job) or compose and run locally (--out).",
    )
    ap.add_argument("--job", type=Path, help="Path to worker-written job.json")
    ap.add_argument("--attempt", type=int, help="Attempt number for --job")
    ap.add_argument("--out", type=Path, help="Run directory for local execution")
    ap.add_argument("overrides", nargs="*", help="Hydra overrides for local execution")
    args = ap.parse_args(argv)
    if args.job is not None:
        if args.out is not None or args.overrides or args.attempt is None:
            ap.error("--job takes --attempt and nothing else")
        job, attempt = args.job, args.attempt
    else:
        if args.out is None:
            ap.error("a local run needs --out (or give --job and --attempt)")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        try:
            job = local_job(args.overrides, args.out)
        except FileExistsError as e:
            ap.error(str(e))
        attempt = _attempt(args.out)

    from exp.lib.rundir import Exit, write_json

    if args.job is None and (job.parent / "result.json").exists():
        status = json.loads((job.parent / "result.json").read_text())["status"]
        print(f"{job.parent} has finished ({status}); remove it to run again")
        return Exit.OK if status == "completed" else Exit.DIVERGED

    from exp.saccade import runner

    try:
        program = load_program(json.loads(job.read_text())["program"])
    except Exception:
        traceback.print_exc()
        write_json(job.parent / "status.json", {"state": "failed", "attempt": attempt})
        return Exit.ERROR
    return runner.run(program, job, attempt=attempt)


if __name__ == "__main__":
    sys.exit(main())
