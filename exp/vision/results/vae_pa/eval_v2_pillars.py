"""Parallel 3-pillar evaluation worker for VAE -> PA v2.

Across all 5 hosts (GPU 0), claims pending pillar evaluation tasks from
``<root>/spec.json`` using ``O_CREAT | O_EXCL`` locks under
``<root>/state/pillar-claims/<task_id>.lock`` and exits once no claimable task
remains:

- **Pillars 1 & 2** (``fnd_dyn gru``): for each ready run's 4 codes
  (``pa-<name>-<final>``, ``pa-<name>-0``, ``vae-<name>-<final>``,
  ``inith-at-vae-<name>``) x ``layers`` (default ``2,3``) x ``dir``
  (``future``, ``past``), writes ``<root>/eval/gru/<code>/L{L}-{dir}-s{seed}.json``
  (encoding ``codes/<code>.pt`` first if missing).
- **Pillar 3** (``fnd_guard now``): for each ready run's 4 codes
  (``pa:h_halves`` / ``pa:vae_halves``), writes
  ``<root>/eval/now/<code>.json``.

Equivalent step-0 codes (``pa-<name>-0`` with the same ``worker._step0_key``)
are evaluated once and mirrored to sibling JSON paths.
"""

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from exp.vision.results.vae_pa import worker

DIRS: tuple[str, ...] = ("future", "past")
LAYERS_DEFAULT = "2,3"
SEED_DEFAULT = 0
VAE_FN = "exp.vision.pa:vae_fn"
H_HALVES_FN = "exp.vision.pa:h_halves"
VAE_HALVES_FN = "exp.vision.pa:vae_halves"


@dataclass(frozen=True)
class PillarTask:
    """One atomic unit of 3-pillar evaluation work."""

    task_id: str
    kind: Literal["gru", "now"]
    code: str
    fn: str
    ckpt_arg: str
    mirrors: tuple[str, ...] = ()
    layers: int | None = None
    direction: str | None = None
    seed: int = SEED_DEFAULT


def parse_layers(raw: str) -> tuple[int, ...]:
    """Parse comma-separated GRU layer counts such as ``'2,3'``."""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"layers must not be empty, got {raw!r}")
    layers = tuple(int(p) for p in parts)
    if any(n <= 0 for n in layers):
        raise ValueError(f"layers must be positive integers, got {layers}")
    return layers


def gru_output_path(
    eval_dir: Path, code: str, layers: int, direction: str, seed: int
) -> Path:
    """Return ``fnd_dyn gru`` JSON path under ``eval_dir``."""
    return eval_dir / "gru" / code / f"L{layers}-{direction}-s{seed}.json"


def now_output_path(eval_dir: Path, code: str) -> Path:
    """Return ``fnd_guard now`` JSON path under ``eval_dir``."""
    return eval_dir / "now" / f"{code}.json"


def ready_specs(
    root: Path, specs: Sequence[worker.TrainSpec]
) -> list[worker.TrainSpec]:
    """Return specs whose training is done or whose final checkpoint exists."""
    ready: list[worker.TrainSpec] = []
    for spec in specs:
        done_p = root / "state" / "train-done" / f"{spec.name}.json"
        ckf = (
            root
            / "runs"
            / spec.name
            / "ckpt"
            / worker._ckpt_name(spec.steps, spec.batch)
        )
        if done_p.exists() or ckf.exists():
            ready.append(spec)
    return ready


def _halves_fn(eval_fn: str) -> str:
    if eval_fn == "exp.vision.pa:h_fn":
        return H_HALVES_FN
    if eval_fn in (H_HALVES_FN, VAE_HALVES_FN):
        return eval_fn
    raise ValueError(f"unsupported eval_fn for fnd_guard now: {eval_fn!r}")


def _pick_group_ckpt0(
    runs_dir: Path, group: Sequence[worker.TrainSpec]
) -> tuple[str, Path]:
    """Pick a representative ``(pa-<name>-0, ck0_path)`` from a step-0 group."""
    for g in group:
        ck0 = runs_dir / g.name / "ckpt" / worker._ckpt_name(0, g.batch)
        if ck0.exists():
            return f"pa-{g.name}-0", ck0
    g0 = group[0]
    return (
        f"pa-{g0.name}-0",
        runs_dir / g0.name / "ckpt" / worker._ckpt_name(0, g0.batch),
    )


def _step0_groups(
    ready: Sequence[worker.TrainSpec],
) -> list[list[worker.TrainSpec]]:
    groups: dict[tuple[Any, ...], list[worker.TrainSpec]] = {}
    for s in ready:
        groups.setdefault((*worker._step0_key(s, "pa"), s.eval_fn), []).append(s)
    return list(groups.values())


def _run_code_specs(
    runs_dir: Path, spec: worker.TrainSpec
) -> tuple[tuple[str, str, str], ...]:
    """Return the 3 non-step0 ``(code, fn, ckpt_arg)`` entries for a run."""
    final_step = spec.steps
    ck0 = runs_dir / spec.name / "ckpt" / worker._ckpt_name(0, spec.batch)
    ckf = runs_dir / spec.name / "ckpt" / worker._ckpt_name(final_step, spec.batch)
    return (
        (f"pa-{spec.name}-{final_step}", spec.eval_fn, str(ckf)),
        (f"vae-{spec.name}-{final_step}", VAE_FN, str(ckf)),
        (f"inith-at-vae-{spec.name}", spec.eval_fn, f"{ck0},{ckf}"),
    )


def build_tasks(
    root: Path,
    specs: Sequence[worker.TrainSpec] | None = None,
    *,
    layers: Sequence[int] = (2, 3),
    seed: int = SEED_DEFAULT,
) -> list[PillarTask]:
    """Build pending ``fnd_dyn gru`` and ``fnd_guard now`` tasks for ready runs."""
    loaded = worker._load_specs(root) if specs is None else list(specs)
    ready = ready_specs(root, loaded)
    if not ready:
        return []

    eval_dir = root / "eval"
    runs_dir = root / "runs"
    groups = _step0_groups(ready)
    tasks: list[PillarTask] = []

    # Pillars 1 & 2: minGRU future / past across requested layers.
    for layer_count in layers:
        for group in groups:
            mirrors = tuple(f"pa-{g.name}-0" for g in group)
            code0, ck0 = _pick_group_ckpt0(runs_dir, group)
            for direction in DIRS:
                if all(
                    gru_output_path(eval_dir, m, layer_count, direction, seed).exists()
                    for m in mirrors
                ):
                    continue
                tasks.append(
                    PillarTask(
                        task_id=f"gru__{code0}__L{layer_count}-{direction}-s{seed}",
                        kind="gru",
                        code=code0,
                        fn=group[0].eval_fn,
                        ckpt_arg=str(ck0),
                        mirrors=mirrors,
                        layers=layer_count,
                        direction=direction,
                        seed=seed,
                    )
                )
        for spec in ready:
            for code, fn, ckpt_arg in _run_code_specs(runs_dir, spec):
                for direction in DIRS:
                    if gru_output_path(
                        eval_dir, code, layer_count, direction, seed
                    ).exists():
                        continue
                    tasks.append(
                        PillarTask(
                            task_id=f"gru__{code}__L{layer_count}-{direction}-s{seed}",
                            kind="gru",
                            code=code,
                            fn=fn,
                            ckpt_arg=ckpt_arg,
                            layers=layer_count,
                            direction=direction,
                            seed=seed,
                        )
                    )

    # Pillar 3: 128 px half-view spatial completion (fnd_guard now).
    for group in groups:
        mirrors = tuple(f"pa-{g.name}-0" for g in group)
        if all(now_output_path(eval_dir, m).exists() for m in mirrors):
            continue
        code0, ck0 = _pick_group_ckpt0(runs_dir, group)
        tasks.append(
            PillarTask(
                task_id=f"now__{code0}",
                kind="now",
                code=code0,
                fn=_halves_fn(group[0].eval_fn),
                ckpt_arg=str(ck0),
                mirrors=mirrors,
            )
        )
    for spec in ready:
        final_step = spec.steps
        ck0 = runs_dir / spec.name / "ckpt" / worker._ckpt_name(0, spec.batch)
        ckf = runs_dir / spec.name / "ckpt" / worker._ckpt_name(final_step, spec.batch)
        h_halves = _halves_fn(spec.eval_fn)
        now_entries = (
            (f"pa-{spec.name}-{final_step}", h_halves, str(ckf)),
            (f"vae-{spec.name}-{final_step}", VAE_HALVES_FN, str(ckf)),
            (f"inith-at-vae-{spec.name}", h_halves, f"{ck0},{ckf}"),
        )
        for code, fn, ckpt_arg in now_entries:
            if now_output_path(eval_dir, code).exists():
                continue
            tasks.append(
                PillarTask(
                    task_id=f"now__{code}",
                    kind="now",
                    code=code,
                    fn=fn,
                    ckpt_arg=ckpt_arg,
                )
            )

    return tasks


def build_encode_cmd(
    task: PillarTask,
    eval_dir: Path,
    *,
    conf: str,
    sets: str,
    data_version: str,
    python_exe: str = sys.executable,
) -> list[str]:
    """Build ``exp.vision.fnd_dyn encode`` CLI command."""
    return [
        python_exe,
        "-m",
        "exp.vision.fnd_dyn",
        "encode",
        "--config",
        conf,
        "--sets",
        sets,
        "--out",
        str(eval_dir),
        "--device",
        "cuda",
        "--places",
        task.code,
        task.fn,
        task.ckpt_arg,
        "--pca",
        "--hires-data",
        data_version,
    ]


def build_gru_cmd(
    task: PillarTask,
    eval_dir: Path,
    *,
    python_exe: str = sys.executable,
) -> list[str]:
    """Build ``exp.vision.fnd_dyn gru`` CLI command."""
    if task.layers is None or task.direction is None:
        raise ValueError(f"gru task missing layers/direction: {task}")
    return [
        python_exe,
        "-m",
        "exp.vision.fnd_dyn",
        "gru",
        "--out",
        str(eval_dir),
        "--code",
        task.code,
        "--layers",
        str(task.layers),
        "--dir",
        task.direction,
        "--seed",
        str(task.seed),
        "--device",
        "cuda",
    ]


def build_now_cmd(
    task: PillarTask,
    eval_dir: Path,
    *,
    conf: str,
    sets: str,
    data_version: str,
    python_exe: str = sys.executable,
) -> list[str]:
    """Build ``exp.vision.fnd_guard now`` CLI command."""
    return [
        python_exe,
        "-m",
        "exp.vision.fnd_guard",
        "now",
        "--config",
        conf,
        "--sets",
        sets,
        "--out",
        str(eval_dir),
        "--device",
        "cuda",
        "--places",
        task.code,
        task.fn,
        task.ckpt_arg,
        "--pca",
        "--hires-data",
        data_version,
    ]


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _mirror_outputs(src: Path, targets: Sequence[Path]) -> None:
    if not src.exists():
        return
    for dst in targets:
        if dst != src and not dst.exists():
            _copy_atomic(src, dst)


def _ensure_encoded_code(
    task: PillarTask,
    root: Path,
    *,
    gpu: str,
    conf: str,
    sets: str,
    data_version: str,
    data_root: str,
    log_handle: Any,
) -> int:
    """Ensure ``eval/codes/<code>.pt`` exists, running ``fnd_dyn encode`` if needed."""
    eval_dir = root / "eval"
    code_pt = eval_dir / "codes" / f"{task.code}.pt"
    if code_pt.exists():
        return 0

    for m in task.mirrors:
        cand = eval_dir / "codes" / f"{m}.pt"
        if cand.exists():
            _copy_atomic(cand, code_pt)
            return 0

    enc_lock = root / "state" / "pillar-claims" / f"enc__{task.code}.lock"
    if worker._try_claim(
        enc_lock,
        {"code": task.code, "pid": os.getpid(), "ts": time.time()},
    ):
        try:
            if code_pt.exists():
                return 0
            cmd = build_encode_cmd(
                task,
                eval_dir,
                conf=conf,
                sets=sets,
                data_version=data_version,
            )
            env = worker._clean_env(gpu, f"pil-enc-{task.code}", data_root)
            log_handle.write(f"[encode] cmd={cmd}\n")
            log_handle.flush()
            res = subprocess.run(
                cmd,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
            return res.returncode
        finally:
            enc_lock.unlink(missing_ok=True)

    # Another worker holds enc_lock for this code; wait until it finishes.
    while enc_lock.exists() and not (root / "STOP").exists():
        time.sleep(2.0)
    return 0 if code_pt.exists() else 1


def _execute_task(
    task: PillarTask,
    root: Path,
    *,
    gpu: str,
    conf: str,
    sets: str,
    data_version: str,
    data_root: str,
) -> int:
    eval_dir = root / "eval"
    log_path = eval_dir / "logs" / f"pillar-{task.task_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mirrors = task.mirrors or (task.code,)

    if task.kind == "gru":
        assert task.layers is not None and task.direction is not None
        out_paths = [
            gru_output_path(eval_dir, m, task.layers, task.direction, task.seed)
            for m in mirrors
        ]
        existing = next((p for p in out_paths if p.exists()), None)
        if existing is not None:
            _mirror_outputs(existing, out_paths)
            return 0
        with log_path.open("w") as f:
            rc = _ensure_encoded_code(
                task,
                root,
                gpu=gpu,
                conf=conf,
                sets=sets,
                data_version=data_version,
                data_root=data_root,
                log_handle=f,
            )
            if rc != 0:
                return rc
            cmd = build_gru_cmd(task, eval_dir)
            env = worker._clean_env(gpu, f"pil-gru-{task.code}", data_root)
            f.write(f"[gru] cmd={cmd}\n")
            f.flush()
            res = subprocess.run(
                cmd,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if res.returncode == 0:
            primary_out = gru_output_path(
                eval_dir, task.code, task.layers, task.direction, task.seed
            )
            _mirror_outputs(primary_out, out_paths)
        return res.returncode

    out_paths = [now_output_path(eval_dir, m) for m in mirrors]
    existing = next((p for p in out_paths if p.exists()), None)
    if existing is not None:
        _mirror_outputs(existing, out_paths)
        return 0
    cmd = build_now_cmd(
        task,
        eval_dir,
        conf=conf,
        sets=sets,
        data_version=data_version,
    )
    env = worker._clean_env(gpu, f"pil-now-{task.code}", data_root)
    with log_path.open("w") as f:
        f.write(f"[now] cmd={cmd}\n")
        f.flush()
        res = subprocess.run(
            cmd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if res.returncode == 0:
        _mirror_outputs(now_output_path(eval_dir, task.code), out_paths)
    return res.returncode


def _claim_next_task(
    tasks: Sequence[PillarTask], root: Path, worker_id: str
) -> PillarTask | None:
    """Prefer tasks whose code is ready or not currently being encoded elsewhere."""
    eval_dir = root / "eval"
    claims_dir = root / "state" / "pillar-claims"

    def _is_blocked_by_encode(t: PillarTask) -> bool:
        if t.kind != "gru":
            return False
        if (eval_dir / "codes" / f"{t.code}.pt").exists():
            return False
        return (claims_dir / f"enc__{t.code}.lock").exists()

    ordered = [
        *[t for t in tasks if not _is_blocked_by_encode(t)],
        *[t for t in tasks if _is_blocked_by_encode(t)],
    ]
    for task in ordered:
        lock = claims_dir / f"{task.task_id}.lock"
        if worker._try_claim(
            lock,
            {
                "worker": worker_id,
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "task_id": task.task_id,
                "ts": time.time(),
            },
        ):
            return task
    return None


def run_worker(args: argparse.Namespace) -> None:
    """Claim and run 3-pillar evaluation tasks until none remain."""
    root = Path(args.root)
    state_dir = root / "state"
    layers = parse_layers(args.layers)
    worker_id = f"{args.host}-gpu{args.gpu}-pillars"
    hb_path = state_dir / "workers" / f"{worker_id}.json"

    def heartbeat(status: str, task_id: str = "") -> None:
        worker._write_json_atomic(
            hb_path,
            {
                "worker": worker_id,
                "pid": os.getpid(),
                "status": status,
                "task": task_id,
                "ts": time.time(),
            },
        )

    heartbeat("started")
    while not (root / "STOP").exists():
        specs = worker._load_specs(root)
        tasks = build_tasks(root, specs, layers=layers, seed=args.seed)
        if not tasks:
            heartbeat("finished")
            return
        task = _claim_next_task(tasks, root, worker_id)
        if task is None:
            heartbeat("finished")
            return

        heartbeat(f"running-{task.kind}", task.task_id)
        t0 = time.monotonic()
        rc = _execute_task(
            task,
            root,
            gpu=args.gpu,
            conf=args.conf,
            sets=args.sets,
            data_version=args.data_version,
            data_root=args.data_root,
        )
        elapsed = round(time.monotonic() - t0, 1)
        sub = "pillar-done" if rc == 0 else "pillar-fail"
        worker._write_json_atomic(
            state_dir / sub / f"{task.task_id}.json",
            {
                "task_id": task.task_id,
                "kind": task.kind,
                "code": task.code,
                "worker": worker_id,
                "rc": rc,
                "sec": elapsed,
                "ts": time.time(),
            },
        )

    heartbeat("stopped")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="eval_v2_pillars")
    ap.add_argument("--root", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--layers", default=LAYERS_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--conf", default=worker.CONF_DEFAULT)
    ap.add_argument("--sets", default=worker.SETS_DEFAULT)
    ap.add_argument("--data-version", default=worker.DATA_VERSION_DEFAULT)
    ap.add_argument("--data-root", default=worker.DATA_ROOT_DEFAULT)
    args = ap.parse_args(argv)
    run_worker(args)


if __name__ == "__main__":
    main()
