"""Screen the foundation's codes on the validation videos only (no Zurich).

For each code with ``lin/<name>.json`` and ``content/<name>.json`` in the
evaluation directories, print

- ``fut`` / ``past``: the two-point linear predictor's mean over the lags of
  $\\log R_{\\mathrm{copy}}$ and $\\log R_{\\mathrm{clim}}$ on the ``val``
  set (the minGRU equalled it on every code of the foundation);
- ``c/pca``: the content readout's validation error at its chosen
  $\\alpha$ over ``pca``'s (the pixels are the same for every code, so the
  ratio is of the error $U$; below 1 is better than ``pca``).

Standard library only, so it runs on a fleet host: ``python3 screen.py
<eval dir> [<eval dir> ...]``. The first directory that has ``pca`` gives the
reference.
"""

import json
import math
import sys
from pathlib import Path


def _lin(path: Path) -> dict[str, tuple[float, float]]:
    out = {}
    for row in json.loads(path.read_text()):
        v = row["sets"]["val"]
        n = len(v["num"])
        copy = sum(math.log(a / b) for a, b in zip(v["num"], v["copy"])) / n
        clim = sum(math.log(a / b) for a, b in zip(v["num"], v["clim"])) / n
        out[row["dir"]] = (copy, clim)
    return out


def _content(path: Path) -> float:
    rows = json.loads(path.read_text())
    return min(rows[0]["val_scales"])


def main(dirs: list[Path]) -> None:
    codes: dict[str, tuple[Path, Path]] = {}
    for d in dirs:
        for f in sorted((d / "lin").glob("*.json")):
            c = d / "content" / f.name
            if c.exists() and f.stem not in codes:
                codes[f.stem] = (f, c)
    ref = _content(codes["pca"][1])
    print(f"{'code':40s} {'fut copy/clim':>16s} {'past copy/clim':>16s} {'c/pca':>7s}")
    for name, (f, c) in sorted(codes.items()):
        lin = _lin(f)
        fu, pa = lin.get("future", (math.nan,) * 2), lin.get("past", (math.nan,) * 2)
        print(
            f"{name:40s} {fu[0]:7.3f} {fu[1]:7.3f}  {pa[0]:7.3f} {pa[1]:7.3f} "
            f"{_content(c) / ref:7.3f}"
        )


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]])
