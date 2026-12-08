"""Fleet-contract run loop for ``exp/saccade``.

Drives a ``Program`` / ``Built`` unit by unit, manages ``RunDir`` atomic JSON
and JSONL outputs, checkpoints, resume truncation, stop requests, divergence
detection, and free-threaded GIL checks.

Calls ``assert_free_threaded("import")`` BEFORE building models (which may
invoke ``torch.compile`` or ``JpegPackReader`` / ``torchvision.io``), and
thereafter checks ``not sys._is_gil_enabled()`` directly so ``torch.compile``
and ``torchvision.io`` never falsely trigger ``Exit.ENV``.
"""

import hashlib
import json
import math
import os
import resource
import shutil
import sys
import sysconfig
import time
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import torch
import yaml
from torch import nn

from exp.lib import ckpt
from exp.lib.provenance import assert_free_threaded, collect, configure_determinism
from exp.lib.rundir import METRICS, EnvError, Exit, RunDir
from exp.saccade.compose import from_dict, to_dict
from exp.saccade.schema import SaccadeConf

__all__ = ["RECORDS", "STATUS_EVERY", "Built", "Program", "Schedule", "every", "run"]

STATUS_EVERY = 30.0
RECORDS = ("grad.jsonl",)
_SPLITS = ("val", "test")


def every(seconds: float, unit: float) -> int:
    """Convert virtual time interval ``seconds`` into whole units of ``unit`` s."""
    if seconds <= 0.0:
        return 0
    return max(1, round(seconds / unit))


def _assert_gil_disabled(where: str) -> None:
    """Verify the GIL remains disabled on free-threaded Python without rejecting
    ``torch._dynamo`` imported by ``torch.compile`` or ``torchvision.io``."""
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        is_enabled = getattr(sys, "_is_gil_enabled", None)
        if is_enabled is None or bool(is_enabled()):
            raise EnvError(f"{where}: the GIL is enabled")


@dataclass(frozen=True, kw_only=True)
class Schedule:
    """Loop schedule in discrete units (chunks)."""

    units: int
    unit: str = "step"
    seconds: float | None = None
    log: int = 0
    evaluate: int = 0
    ckpt: int = 0
    ckpt_at: tuple[int, ...] = ()
    viz: int = 0
    resume: int = 0
    test: bool = False

    def t(self, u: int) -> float:
        """Virtual stream time at unit ``u``."""
        return float(u) if self.seconds is None else u * self.seconds


class Built(Protocol):
    """Built run instance driven unit by unit by ``runner.run``."""

    @property
    def schedule(self) -> Schedule: ...

    def advance(self) -> None: ...

    def log(self) -> dict[str, float | None]: ...

    def rows(self) -> Mapping[str, list[dict[str, Any]]]: ...

    def evaluate(self, split: str) -> dict[str, float]: ...

    def diverged(self, row: Mapping[str, float]) -> str | None: ...

    def objective(
        self, row: Mapping[str, Any] | None, *, diverged: bool
    ) -> float | None: ...

    def modules(self) -> dict[str, nn.Module]: ...

    def visualize(self, out: Path) -> None: ...

    def resume_state(self) -> tuple[Mapping[str, Any], dict[str, Any]]: ...

    def final(self) -> dict[str, dict[str, Any]]: ...

    def close(self) -> None: ...


class Program(Protocol):
    """Factory creating a ``Built`` for ``SaccadeConf``."""

    def build(
        self, conf: SaccadeConf, run_dir: Path, resume: Mapping[str, Any] | None
    ) -> Built: ...


def _finite(value: object) -> bool:
    return not isinstance(value, float) or math.isfinite(value)


def _clean(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: (v if _finite(v) else None) for k, v in row.items()}


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _peak(device: str) -> dict[str, float]:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 1e6 if sys.platform == "darwin" else rss / 1024
    gpu = 0.0
    if device.startswith("cuda") and torch.cuda.is_available():
        gpu = torch.cuda.max_memory_allocated(torch.device(device)) / 2**20
    return {"rss_mb": round(rss_mb, 1), "gpu_mem_mb": round(gpu, 1)}


def _now() -> str:
    return datetime.now().astimezone().isoformat()


class _Status:
    """Writes ``status.json`` heartbeat."""

    def __init__(self, rd: RunDir, attempt: int) -> None:
        self._rd = rd
        self._attempt = attempt
        self.device = "cpu"
        self.unit, self.t, self.of = 0, 0.0, 0.0
        self.fps: float | None = None
        self.eta: float | None = None

    def write(self, state: str) -> None:
        self._rd.write_json(
            "status.json",
            {
                "state": state,
                "attempt": self._attempt,
                "pid": os.getpid(),
                "pgid": os.getpgid(0),
                "frame": self.unit,
                "t": self.t,
                "of": self.of,
                "fps": self.fps,
                "eta": self.eta,
                **_peak(self.device),
                "wall": _now(),
            },
        )


def _write_code(rd: RunDir, job: Mapping[str, Any]) -> None:
    for name in ("CODE.json", "code.diff"):
        if (rd.root / name).exists():
            continue
        if Path(name).is_file():
            shutil.copyfile(name, rd.root / name)
        elif name == "CODE.json":
            rd.write_json(name, dict(job.get("code", {})))
        else:
            (rd.root / name).write_text("")


def _last_rows(rd: RunDir) -> dict[str, dict[str, Any]]:
    path = rd.root / "evals.jsonl"
    last: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                last[str(row["split"])] = row
    return last


def run(program: Program, job: Path, *, attempt: int) -> int:
    """Execute ``job`` as ``attempt`` under the fleet contract and return an ``Exit`` code."""
    rd = RunDir(job.parent, metrics=(*METRICS, *RECORDS))
    status = _Status(rd, attempt)
    try:
        return _Loop(program, rd, status, attempt).run()
    except EnvError:
        traceback.print_exc()
        status.write("env")
        return Exit.ENV
    except Exception:
        traceback.print_exc()
        status.write("failed")
        return Exit.ERROR
    finally:
        rd.close()


class _Loop:
    def __init__(
        self, program: Program, rd: RunDir, status: _Status, attempt: int
    ) -> None:
        self._program = program
        self._rd = rd
        self._status = status
        self._attempt = attempt
        self._job = rd.read_job()
        self._evaluated = False

    def run(self) -> int:
        rd, job = self._rd, self._job
        conf = from_dict(job["config"])
        self._conf = conf
        self._status.device = conf.device
        # Check before build (torch.compile / torchvision.io import torch._dynamo).
        assert_free_threaded("import")
        configure_determinism(conf.device)
        rd.write_json(
            f"provenance/attempt-{self._attempt}.json",
            collect(job, attempt=self._attempt),
        )
        _write_code(rd, job)
        (rd.root / "config.yaml").write_text(
            yaml.safe_dump(to_dict(conf), sort_keys=False)
        )
        tree = ckpt.load_resume(rd.root, group=job["group"])
        if tree is None:
            rd.truncate(dict.fromkeys(rd.metrics, 0))
            u = 0
        else:
            rd.truncate(tree["offsets"])
            u = int(tree["frame"])
        self._status.unit = u
        self._status.write("running")
        built = self._program.build(conf, rd.root, tree)
        try:
            if not conf.model.compile_model:
                _assert_gil_disabled("build")
            return self._drive(built, u)
        finally:
            built.close()

    def _drive(self, built: Built, u: int) -> int:
        s = self._s = built.schedule
        rd, status = self._rd, self._status
        self._last = _last_rows(rd)
        self._stream = rd.jsonl("stream.jsonl")
        self._evals = rd.jsonl("evals.jsonl")
        self._timing = rd.jsonl("timing.jsonl")
        status.of = s.t(s.units)
        self._start, self._wall0 = u, time.monotonic()
        beat = self._wall0 + STATUS_EVERY
        if u == 0 and (s.ckpt or s.ckpt_at):
            self._save_eval(built, 0)
        while u < s.units:
            built.advance()
            u += 1
            reason = self._after(built, u)
            if reason is not None:
                return self._finish(built, u, diverged=reason)
            saved = bool(s.resume) and u % s.resume == 0
            if saved:
                self._save_resume(built, u)
            if rd.stop_requested():
                if not saved:
                    self._save_resume(built, u)
                self._beat(u)
                status.write("stopped")
                return Exit.STOPPED
            if time.monotonic() >= beat:
                self._beat(u)
                status.write("running")
                beat = time.monotonic() + STATUS_EVERY
        reason = None
        if u == self._start and s.units > 0:
            reason = self._evaluate_end(built, u)
        return self._finish(built, u, diverged=reason)

    def _after(self, built: Built, u: int) -> str | None:
        s = built.schedule
        t = s.t(u)
        for name, rows in built.rows().items():
            out = self._rd.jsonl(name)
            for row in rows:
                out.append(row)
        if s.log and u % s.log == 0:
            values = built.log()
            self._stream.append({"t": t, f"{s.unit}s": u, **_clean(values)})
            bad = [k for k, v in values.items() if not _finite(v)]
            if bad:
                return f"{', '.join(bad)} not finite at t={t:g}"
        ckpt_due = (bool(s.ckpt) and u % s.ckpt == 0) or u in s.ckpt_at
        splits: list[str] = []
        if s.evaluate and (u % s.evaluate == 0 or u == s.units):
            splits.append("val")
        if s.test and (ckpt_due or u == s.units):
            splits.append("test")
        reason = self._evaluate(built, u, splits)
        if ckpt_due:
            self._save_eval(built, u)
        if s.viz and u % s.viz == 0:
            built.visualize(self._rd.root / "viz" / f"{t:07.1f}")
        return reason

    def _save_eval(self, built: Built, u: int) -> None:
        ckpt.save_eval(
            self._rd.root,
            program=self._conf.program,
            group=self._job["group"],
            t=built.schedule.t(u),
            frame=u,
            modules=built.modules(),
        )

    def _evaluate_end(self, built: Built, u: int) -> str | None:
        s = built.schedule
        due = {"val": bool(s.evaluate), "test": s.test}
        splits = [
            x for x in _SPLITS if due[x] and self._last.get(x, {}).get(s.unit) != u
        ]
        return self._evaluate(built, u, splits)

    def _evaluate(self, built: Built, u: int, splits: list[str]) -> str | None:
        s = built.schedule
        t = s.t(u)
        reason = None
        for split in splits:
            wall = time.monotonic()
            values = built.evaluate(split)
            row = {"t": t, s.unit: u, "split": split, **values}
            self._evals.append(_clean(row))
            self._last[split] = _clean(row)
            self._timing.append(
                {
                    "wall": _now(),
                    "t": t,
                    "split": split,
                    "eval_s": time.monotonic() - wall,
                }
            )
            reason = reason or built.diverged(values)
        if splits:
            self._rd.sync()
            if not self._evaluated:
                if not self._conf.model.compile_model:
                    _assert_gil_disabled("evaluate")
                self._evaluated = True
        return reason

    def _save_resume(self, built: Built, u: int) -> None:
        mujou_state, host = built.resume_state()
        ckpt.save_resume(
            self._rd.root,
            group=self._job["group"],
            frame=u,
            mujou_state=mujou_state,
            host=host,
            offsets=self._rd.sync(),
        )

    def _beat(self, u: int) -> None:
        status = self._status
        elapsed = max(time.monotonic() - self._wall0, 1e-9)
        status.unit, status.t = u, self._s.t(u)
        status.fps = (u - self._start) / elapsed
        left = self._s.units - u
        status.eta = left / status.fps if status.fps > 0 else None
        self._timing.append({"wall": _now(), "unit": u, "fps": status.fps})

    def _finish(self, built: Built, u: int, *, diverged: str | None) -> int:
        rd, s = self._rd, built.schedule
        self._beat(u)
        rd.sync()
        final = dict(self._last)
        final |= built.final()
        final["timing"] = {"fps": self._status.fps}
        result = {
            "schema": 1,
            "status": "completed" if diverged is None else "diverged",
            "reason": diverged,
            "t_end": s.t(u),
            f"{s.unit}s": u,
            "final": final,
            "criteria": self._criteria(final),
            "objective": built.objective(
                self._last.get("val"), diverged=diverged is not None
            ),
            "metrics_sha256": {
                name.removesuffix(".jsonl"): _sha256(rd.root / name)
                for name in rd.metrics
            },
            "peak": _peak(self._conf.device),
        }
        rd.write_json("result.json", result)
        ckpt.clear_resume(rd.root)
        rd.write_manifest()
        self._status.write(result["status"])
        return Exit.OK if diverged is None else Exit.DIVERGED

    def _criteria(self, final: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        row = final.get("test") or final.get("val") or {}
        out: dict[str, Any] = {}
        for key, threshold in self._conf.measure.criteria.items():
            value = row.get(key)
            passed = isinstance(value, int | float) and value < threshold
            out[key] = {
                "value": value,
                "threshold": threshold,
                "pass": passed if key in row else None,
            }
        return out
