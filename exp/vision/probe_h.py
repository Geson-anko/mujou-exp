r"""A diagnosis of the reading (``plans/jepa-audit.md`` 6): does a frozen
code's linear readout of the frames lose by the screen's reading (the PCA's
top 64 whitened components) or by the code itself?

**The readouts** of a code $f$ of a stack: ``w64`` the screen's code (of a
``places`` factory, its PCA of ``GeomConf.pca_dim`` on the reference stacks
by ``pca``'s rule, then ``midpoint.Whitener`` of ``GeomConf.k``; of
``pixels``, the pixels' ``pca``) and ``full`` the factory's every
coordinate (``recipe.h_fn``: $\mathrm{vec}(h)$, $256 \times 1024$; of
``pixels``, the stack's pixels in [0, 1], $8 \times 3 \times 64^2$).

**The targets**: of a stack $t$ of a video, the last frame of the stack
$t + \Delta$ of the same video averaged to 32 x 32 (``fidelity.pool_obs``),
$\Delta$ of ``ProbeConf.lags`` stacks (0 the stack's own: the content; 1, 4, 16:
0.8, 3.2, 12.8 s ahead). The stacks are ``fnd_dyn``'s (non-overlapping, of
the roles of ``split_videos``); of each role ``ProbeConf`` draws anchors $t$
whose $t + \max \Delta$ is of the video.

**The fit** (``ridge_dual``): the ridge $\hat y = (f - \bar f) A + \bar y$
of ``train``, in its dual form $A = F_c^\top (K + \alpha I)^{-1} Y_c$ with
$K = F_c F_c^\top$ (exact for any width: the primal $(F_c^\top F_c +
\alpha I)^{-1} F_c^\top Y_c$ is the same matrix), $\alpha = s
\,\mathrm{tr}(K) / N$ of ``ProbeConf.scales``, chosen of each $\Delta$ by
the least error on ``val``, and of ``rec`` the ratio $R = \sum \lVert y -
\hat y \rVert^2 / \sum \lVert y - \bar y \rVert^2$ ($\bar y$ of ``train``).
"""

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from exp.lib.fidelity import pool_obs
from exp.lib.midpoint import Whitener
from exp.lib.provenance import configure_determinism
from exp.lib.tours.walking_tours import videos
from exp.lib.video_io import U8Reader
from exp.vision.dyn_eval import split_videos
from exp.vision.fill_eval import FillConf
from exp.vision.fnd_dyn import FndConf, _conf_of, code_fn, stack_starts
from exp.vision.fnd_guard import _factory
from exp.vision.geom_eval import GeomConf
from exp.vision.width_eval import WidthConf, sets_and_ref

__all__ = ["ProbeConf", "anchors", "ridge_dual", "probe_rows", "main"]

_F64 = torch.float64
CHUNK = 16384  # the code's coordinates of one product of the Gram matrices


@dataclass(frozen=True)
class ProbeConf:
    """The lags (stacks ahead, 0.8 s each), the anchors drawn of each role
    and the ridge's scales."""

    lags: tuple[int, ...] = (0, 1, 4, 16)
    n: tuple[tuple[str, int], ...] = (("train", 4000), ("val", 1000), ("rec", 2000))
    scales: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
    seed: int = 7001
    batch: int = 32  # stacks encoded at a time


def anchors(lengths: Sequence[int], lag: int, n: int, gen: torch.Generator) -> Tensor:
    """``n`` anchors ``(n, 2)`` (video, stack) drawn without replacement,
    uniformly over the stacks $t$ of the videos of ``lengths`` stacks whose
    $t + $ ``lag`` is of the same video (all of them if fewer), sorted."""
    pairs = [(v, t) for v, m in enumerate(lengths) for t in range(m - lag)]
    if not pairs:
        return torch.zeros(0, 2, dtype=torch.long)
    every = torch.tensor(pairs, dtype=torch.long)
    pick = torch.randperm(len(every), generator=gen)[: min(n, len(every))]
    return every[pick.sort().values]


def ridge_dual(
    f: Tensor, y: Tensor, evals: Sequence[Tensor], scales: Sequence[float]
) -> list[list[Tensor]]:
    r"""Of the ridge of ``f`` ``(N, D)`` to ``y`` ``(N, m)`` (module
    docstring), the predictions of each of ``evals`` ``(N_e, D)`` at each
    $\alpha = s\,\mathrm{tr}(K)/N$ of ``scales``: ``[scale][eval]`` ``(N_e,
    m)`` float64."""
    mu_f, mu_y = f.double().mean(0), y.double().mean(0)

    def gram(a: Tensor) -> Tensor:  # (N_a, N) in float64, CHUNK columns at a time
        out = a.new_zeros(len(a), len(f), dtype=_F64)
        for c in range(0, f.shape[1], CHUNK):
            fc = f[:, c : c + CHUNK].double() - mu_f[c : c + CHUNK]
            out += (a[:, c : c + CHUNK].double() - mu_f[c : c + CHUNK]) @ fc.T
        return out

    k = gram(f)  # (N, N)
    lam, u = torch.linalg.eigh(k)
    lam = lam.clamp_min(0.0)
    proj = u.T @ (y.double().to(k.device) - mu_y.to(k.device))  # (N, m)
    cross = [gram(e) @ u for e in evals]  # (N_e, N)
    base = float(k.trace()) / len(f)
    out = []
    for s in scales:
        coef = proj / (lam + s * base)[:, None]
        out.append([(c @ coef + mu_y.to(c.device)).cpu() for c in cross])
    return out


def _role_data(
    fn: Callable[[Tensor], Tensor], conf: Any, root: Path, names: Sequence[str],
    n: int, gen: torch.Generator, pc: ProbeConf, dev: torch.device,
) -> tuple[Tensor, Tensor]:  # fmt: skip
    """The codes ``(n, D)`` float32 on ``dev`` of the anchors of a role's
    videos ``names`` and their targets ``(n, len(lags), 3 32^2)``."""
    t = conf.data.tours
    span = (t.frames - 1) * t.stride
    offsets = torch.arange(t.frames) * t.stride
    readers = [U8Reader(root / v) for v in names]
    starts = [stack_starts(len(r), t.frames, t.stride) for r in readers]
    picks = anchors([len(s) for s in starts], max(pc.lags), n, gen)
    codes, ys = [], []
    for c in picks.split(pc.batch):
        xs, obs = [], []
        for v, i in c.tolist():
            r, s = readers[v], starts[v]
            xs.append(r[int(s[i]) : int(s[i]) + span + 1][offsets])
            obs.append(torch.stack([r[int(s[i + d]) + span] for d in pc.lags]))
        with torch.no_grad():
            codes.append(fn(torch.stack(xs).to(dev)).float())
        ys.append(pool_obs(torch.cat(obs), 32).unflatten(0, (len(c), len(pc.lags))))
    return torch.cat(codes), torch.cat(ys)


def probe_rows(
    fn: Callable[[Tensor], Tensor], conf: Any, root: Path, pc: ProbeConf,
    fconf: FndConf = FndConf(),
) -> dict[str, Any]:  # fmt: skip
    """The readout's rows (module docstring) of the code ``fn``: of each lag,
    the chosen scale and $R$ of ``val`` and ``rec``."""
    dev = torch.device(conf.device)
    names = [v for v in videos(root) if v != conf.data.tours.held_out]
    roles = split_videos(names, fconf.split_seed)
    gen = torch.Generator().manual_seed(pc.seed)
    data = {r: _role_data(fn, conf, root, roles[r], m, gen, pc, dev) for r, m in pc.n}
    (f, y), (fv, yv), (fr, yr) = data["train"], data["val"], data["rec"]
    preds = ridge_dual(f, y.flatten(1), [fv, fr], pc.scales)
    ybar = y.double().mean(0)
    rows = []
    for j, lag in enumerate(pc.lags):

        def err(p: Tensor, target: Tensor) -> float:
            q = p.unflatten(1, (len(pc.lags), -1))[:, j].cpu()
            return float((q - target[:, j].double()).square().sum())

        val = [err(p[0], yv) for p in preds]
        best = min(range(len(pc.scales)), key=val.__getitem__)
        den_v = float((yv[:, j].double() - ybar[j]).square().sum())
        den_r = float((yr[:, j].double() - ybar[j]).square().sum())
        rows.append({"lag": lag, "scale": pc.scales[best],
                     "val_R": val[best] / den_v,
                     "rec_R": err(preds[best][1], yr) / den_r})  # fmt: skip
    return {"rows": rows, "n": {r: len(d[0]) for r, d in data.items()},
            "dim": int(f.shape[1])}  # fmt: skip


def _code(
    kind: str, spec: str, arg: str, conf: Any, sets_dir: Path, root: Path | None,
    gconf: GeomConf,
) -> tuple[Callable[[Tensor], Tensor], Path]:  # fmt: skip
    """The code of a ``kind`` (``w64``, ``full``) of ``spec`` (``pixels`` or
    a factory ``module:function`` of ``arg``) and the data's root."""
    _, _, ref, root = sets_and_ref(conf, sets_dir, root, gconf, WidthConf(),
                                   FillConf(), None, None)  # fmt: skip
    if kind == "full":
        if spec == "pixels":
            return (lambda x: x.flatten(1).float() / 255), root
        return _factory(spec)(arg, conf.device), root
    if spec == "pixels":
        fn = code_fn("pca", conf, ref, gconf=gconf)
    else:
        fn = code_fn("places-pca", conf, ref, arg=f"{spec}={arg}", gconf=gconf)
    dev = torch.device(conf.device)
    with torch.no_grad():
        raw = torch.cat([fn(c.to(dev)).double().cpu() for c in ref.split(64)])
    wh = Whitener.fit(raw, gconf.k, c_eps=gconf.c_eps)
    return (lambda x: wh.white(fn(x).double().cpu()).to(dev)), root


def main(argv: Sequence[str] | None = None) -> Path:
    p = argparse.ArgumentParser(prog="python -m exp.vision.probe_h")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--kind", choices=("w64", "full"), required=True)
    p.add_argument("--code", required=True, help="pixels, or module:function")
    p.add_argument("--arg", default="")
    p.add_argument("--root", type=Path)
    p.add_argument("--device")
    a = p.parse_args(argv)
    conf = _conf_of(a.config, a.device)
    configure_determinism(conf.device)
    pc = ProbeConf()
    fn, root = _code(a.kind, a.code, a.arg, conf, a.sets, a.root, GeomConf())
    out = probe_rows(fn, conf, root, pc)
    target = a.out / "probe" / f"{a.name}-{a.kind}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = {"name": a.name, "kind": a.kind, "code": a.code, "arg": a.arg,
            "probe": asdict(pc)}  # fmt: skip
    target.write_text(json.dumps(meta | out, indent=1))
    return target


if __name__ == "__main__":
    main()
