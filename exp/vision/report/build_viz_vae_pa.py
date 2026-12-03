"""Build ``exp/vision/viz-vae-pa.html``, the standalone interactive visualization
companion for VAE -> PA (Panels A-D: 24-scene frame-0 recon, PAPredictor decoded
predictions, +/-10.4s horizon strips & curves, and Pillar 3 half-screen completion).
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

from exp.vision.report.build_vae_pa import render

HERE = Path(__file__).parent
ROOT = HERE.parents[2]


def _round_nested(obj: Any, digits: int = 5) -> Any:
    """Round floats recursively inside JSON-like structures to keep HTML compact."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return float(f"{obj:.{digits}g}")
    if isinstance(obj, list):
        return [_round_nested(x, digits) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_nested(v, digits) for k, v in obj.items()}
    return obj


def build_data(
    summary: dict[str, Any], *, v2s4_extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Assemble visualization JSON from ``viz_vae_pa.py`` output."""
    out = _round_nested(summary, 5)
    if v2s4_extra is not None:
        out["v2s4_extra"] = _round_nested(v2s4_extra, 5)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument(
        "--summary",
        type=Path,
        default=Path(
            "/nas/geson/mujou-exp/runs/vae-pa-v2-s4/viz_flagship/viz_summary.json"
        ),
    )
    ap.add_argument(
        "--extra", type=Path, help="optional v2s4 visualization summary JSON"
    )
    ap.add_argument("--template", type=Path, default=HERE / "viz_vae_pa.html.in")
    ap.add_argument(
        "--out", type=Path, default=ROOT / "exp" / "vision" / "viz-vae-pa.html"
    )
    args = ap.parse_args(argv)
    summary = json.loads(args.summary.read_text())
    extra = json.loads(args.extra.read_text()) if args.extra is not None else None
    data = build_data(summary, v2s4_extra=extra)
    render(data, args.template, args.out)


if __name__ == "__main__":
    main()
