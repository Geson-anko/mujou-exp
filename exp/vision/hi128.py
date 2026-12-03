r"""The 128 px data of the VAE -> PA stage (``plans/vae-pa.md`` 9.1, 9.2; P0):
the Walking Tours prepared again at 128 px (``walking_tours prepare --size
128``, its own ``data_version``) of the same videos, fps and frame numbers as
the 64 px data, so that a (video, frame) place names the same instant in
both.

**The check** (``check``, 9.2), of every video of the 64 px data:

- (a) the 128 px data has the video, of as many frames;
- (b) the times agree: of ``count`` frames $f$ drawn uniformly without
  replacement from those with both neighbours ($1 \le f \le F - 2$), with
  $\bar x$ the 128 px frame shrunk to 64 by the area average (the mean of
  each 2 x 2) and $x_g$ the 64 px data, $d(\bar x, x_f) < d(\bar x, x_g)$
  for each neighbour $g = f \pm 1$ the video moves to ($d(x_f, x_g) >$
  ``hires.MOVING`` = 2 levels), $d$ the mean absolute difference (the form
  of ``exp.lib.tours.hires``'s check (b)). A few levels of difference from
  the order of the colour conversion is no failure (``hires``'s record).

**The stacks** of a place: ``stacks_at`` reads the stacks ending at
(video, frame) places from any prepared data, so the evaluation's places
(``fill_eval``'s ``places``) read their 128 px stacks, and ``check_places``
stops when those shrunk to 64 px differ from the 64 px stacks of the places
by ``hires.MOVING`` levels or more on average; ``hires_conf`` is a
run's config moved to the 128 px data, whose ``iid.Units`` draw the
training stacks of the same law as the 64 px ones (the same videos, the
same held-out Zurich)::

    python -m exp.vision.hi128 check --lo ad6e56b5995e --hi <data_version> \
        --out runs/vae-pa/p0-check.json [--count 200]
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from exp.lib.tours.hires import MOVING
from exp.lib.tours.stacks import tours_root
from exp.lib.tours.walking_tours import videos
from exp.lib.video_io import U8Reader
from exp.vision.compose import from_dict
from exp.vision.schema.run import RunConf

__all__ = [
    "CHECK_SEED",
    "COUNT",
    "check",
    "check_places",
    "check_video",
    "hires_conf",
    "main",
    "stacks_at",
]

CHECK_SEED = 9201  # the frames of (b)
COUNT = 200  # frames of (b) a video (9.2: at least 100)


def _diff(a: Tensor, b: Tensor) -> float:
    return float((a.double() - b.double()).abs().mean())


def check_video(lo: U8Reader, hi: U8Reader, count: int, seed: int) -> dict[str, Any]:
    """The checks (module docstring) of one video's 64 px frames ``lo`` and
    128 px frames ``hi``: ``frames`` (both counts), ``a``, and of (b) the
    frames drawn (``checked``), the comparisons with a moving neighbour
    (``compared``), the frames that fail (``failed``, their numbers), the
    mean of $d(\\bar x, x_f)$ (``d_same``), the least margin $d(\\bar x,
    x_g) - d(\\bar x, x_f)$ (``margin_min``) and ``b``."""
    n_lo, n_hi = len(lo), len(hi)
    row: dict[str, Any] = {"frames": [n_lo, n_hi], "a": n_lo == n_hi}
    if not row["a"] or n_lo < 3:
        return row | {"checked": 0, "compared": 0, "failed": [], "b": False}
    k = hi.shape[-1] // lo.shape[-1]
    gen = torch.Generator().manual_seed(seed)
    picks = 1 + torch.randperm(n_lo - 2, generator=gen)[:count]
    failed, same, margins = [], [], []
    for f in sorted(picks.tolist()):
        down = F.avg_pool2d(hi[f].double()[None], k)[0]
        d_f = _diff(down, lo[f])
        same.append(d_f)
        ok = True
        for g in (f - 1, f + 1):
            if _diff(lo[f], lo[g]) > MOVING:
                margins.append(_diff(down, lo[g]) - d_f)
                ok = ok and margins[-1] > 0
        if not ok:
            failed.append(f)
    return row | {
        "checked": len(same),
        "compared": len(margins),
        "failed": failed,
        "d_same": sum(same) / len(same),
        "margin_min": min(margins, default=None),
        "b": not failed and len(margins) > 0,
    }


def check(lo_root: Path, hi_root: Path, *, count: int = COUNT,
          seed: int = CHECK_SEED) -> dict[str, Any]:  # fmt: skip
    """The checks (module docstring) of every video of ``lo_root`` against
    ``hi_root``: ``videos`` (a ``check_video`` row each, video ``i`` of
    ``seed + i``), ``missing`` (the videos ``hi_root`` lacks) and ``ok``
    (every video has (a) and (b) and at least ``min(count, F - 2)`` frames
    checked)."""
    names, have = videos(lo_root), set(videos(hi_root))
    rows: dict[str, Any] = {}
    for i, v in enumerate(names):
        if v in have:
            rows[v] = check_video(U8Reader(lo_root / v), U8Reader(hi_root / v),
                                  count, seed + i)  # fmt: skip
    missing = [v for v in names if v not in have]
    ok = not missing and all(
        r["a"] and r["b"] and r["checked"] >= min(count, r["frames"][0] - 2)
        for r in rows.values()
    )
    return {"videos": rows, "missing": missing, "count": count, "seed": seed, "ok": ok}


def stacks_at(
    root: Path, places: Sequence[tuple[str, int]], frames: int, stride: int
) -> Tensor:
    """The stacks u8 ``(N, frames, 3, S, S)`` of the data at ``root``
    ending at the (video, frame) ``places`` (their newest frame, as
    ``StackedTourFrames.locate``), oldest first, ``stride`` frames apart."""
    back = torch.arange(frames - 1, -1, -1) * stride
    readers: dict[str, U8Reader] = {}
    out = []
    for v, end in places:
        if v not in readers:
            readers[v] = U8Reader(root / v)
        out.append(readers[v][end - back])
    return torch.stack(out)


def check_places(hi: Tensor, lo: Tensor) -> float:
    """The mean absolute difference (levels) of the stacks ``hi`` u8 ``(N,
    n, 3, kS, kS)`` shrunk by the area average to ``lo``'s ``(N, n, 3, S,
    S)``, the same places read from the two data.

    Raises:
        ValueError: It is not below ``hires.MOVING``: the stacks are not of
            the same instants.
    """
    k = hi.shape[-1] // lo.shape[-1]
    down = F.avg_pool2d(hi.flatten(0, 1).double(), k).unflatten(0, hi.shape[:2])
    d = _diff(down, lo)
    if not d < MOVING:
        raise ValueError(f"the high-resolution stacks differ from the places' by "
                         f"{d:.2f} levels on average (not below {MOVING})")  # fmt: skip
    return d


def hires_conf(d: dict[str, Any], data_version: str, device: str) -> RunConf:
    """The config ``d`` (a dict of ``to_dict``) on ``device`` moved to the
    data ``data_version`` of 128 px (its ``data.tours`` otherwise the
    same)."""
    d = json.loads(json.dumps(d))
    d["device"] = device
    d["data"]["tours"] |= {"data_version": data_version, "size": 128}
    return from_dict(d)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(prog="python -m exp.vision.hi128")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="9.2: the frame counts and the times")
    c.add_argument("--lo", required=True, help="the 64 px data_version")
    c.add_argument("--hi", required=True, help="the 128 px data_version")
    c.add_argument("--lo-root", type=Path, help="instead of tours_root(--lo)")
    c.add_argument("--hi-root", type=Path, help="instead of tours_root(--hi)")
    c.add_argument("--count", type=int, default=COUNT)
    c.add_argument("--seed", type=int, default=CHECK_SEED)
    c.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    lo = a.lo_root or tours_root(a.lo)
    hi = a.hi_root or tours_root(a.hi)
    rec = {"lo": a.lo, "hi": a.hi} | check(lo, hi, count=a.count, seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1))
    print(f"ok={rec['ok']} missing={rec['missing']}")
    for v, r in rec["videos"].items():
        print(f"{v:14s} a={r['a']} b={r['b']} checked={r['checked']} "
              f"compared={r['compared']} failed={len(r['failed'])} "
              f"margin_min={r.get('margin_min')}")  # fmt: skip
    return rec


if __name__ == "__main__":
    main()
