"""Build ``exp/vision/viz-vae-pa-stream.html``, the standalone interactive visualization
companion for Causal Online Stream VAE -> PA (comparing Sheet A: Stream BP / PC-ALM /
87M 10-loop models, and Sheet B: Stream BP 10-loop / true B=1 2-loop / i.i.d. v2s6 BP
60k across Panels A-D using 100% lossless native-resolution PNG strips).
"""

import argparse
import json
from pathlib import Path
from typing import Any

from exp.vision.report.build_vae_pa import render
from exp.vision.report.build_viz_vae_pa import _round_nested

HERE = Path(__file__).parent
ROOT = HERE.parents[2]


def build_data(
    stream_summary: dict[str, Any],
    vs_iid_summary: dict[str, Any],
) -> dict[str, Any]:
    """Assemble dual-sheet visualization JSON from two ``viz_vae_pa`` outputs."""
    return {
        "sheets": {
            "stream": _round_nested(stream_summary, 5),
            "vs_iid": _round_nested(vs_iid_summary, 5),
        }
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument(
        "--stream",
        type=Path,
        default=Path(
            "/nas/geson/mujou-exp/runs/vae-pa-stream/viz-stream/viz_summary.json"
        ),
    )
    ap.add_argument(
        "--vs-iid",
        type=Path,
        default=Path(
            "/nas/geson/mujou-exp/runs/vae-pa-stream/viz-vs-iid/viz_summary.json"
        ),
    )
    ap.add_argument("--template", type=Path, default=HERE / "viz_vae_pa_stream.html.in")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "exp" / "vision" / "viz-vae-pa-stream.html",
    )
    args = ap.parse_args(argv)
    stream_summary = json.loads(args.stream.read_text())
    vs_iid_summary = json.loads(args.vs_iid.read_text())
    data = build_data(stream_summary, vs_iid_summary)
    render(data, args.template, args.out)


if __name__ == "__main__":
    main()
