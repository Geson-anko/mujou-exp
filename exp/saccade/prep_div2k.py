"""Prepare DIV2K HR RGB PNGs into a deterministic 720p ``U8Writer`` dataset.

Runs under Python 3.12+ with stdlib, Pillow, and NumPy only (no ``torch`` or
``exp.lib.video_io`` imports) so it can execute directly on storage hosts that
mount raw DIV2K outside training containers.
"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

__all__ = [
    "DIV2K_FPS",
    "DIV2K_HEIGHT",
    "DIV2K_TRAIN_DIR",
    "DIV2K_VALID_DIR",
    "DIV2K_WIDTH",
    "FRAMES",
    "INDEX",
    "main",
    "prepare_div2k",
    "resize_and_pad_rgb",
    "verify_div2k_dataset",
]

DIV2K_WIDTH = 1280
DIV2K_HEIGHT = 720
DIV2K_FPS = 1.0
DIV2K_TRAIN_DIR = "DIV2K_train_HR"
DIV2K_VALID_DIR = "DIV2K_valid_HR"
FRAMES = "frames.u8"
INDEX = "index.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def resize_and_pad_rgb(
    image: Image.Image,
    width: int = DIV2K_WIDTH,
    height: int = DIV2K_HEIGHT,
) -> np.ndarray:
    """Aspect-preserving LANCZOS resize + centered zero-padding to ``(height, width, 3)`` uint8."""
    if width < 2 or height < 2:
        raise ValueError(f"target size must be >= (2, 2), got {(width, height)}")
    rgb = image.convert("RGB")
    src_w, src_h = rgb.size
    if src_w < 1 or src_h < 1:
        raise ValueError(f"source image has invalid size {(src_w, src_h)}")

    scale = min(float(width) / float(src_w), float(height) / float(src_h))
    new_w = max(1, min(width, round(src_w * scale)))
    new_h = max(1, min(height, round(src_h * scale)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    pad_x = (width - new_w) // 2
    pad_y = (height - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w, :] = np.asarray(
        resized, dtype=np.uint8
    )
    return canvas


def _list_pngs(split_src: Path) -> list[Path]:
    if not split_src.is_dir():
        raise FileNotFoundError(f"DIV2K split directory not found: {split_src}")
    paths = sorted(
        (p for p in split_src.iterdir() if p.is_file() and p.suffix.lower() == ".png"),
        key=lambda p: p.name,
    )
    if not paths:
        raise ValueError(f"no PNG files found in {split_src}")
    return paths


def _pack_split(
    src_dir: Path,
    out_dir: Path,
    *,
    split_name: str,
    width: int,
    height: int,
    fps: float,
) -> tuple[dict[str, Any], bytes]:
    paths = _list_pngs(src_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_path = out_dir / FRAMES
    hasher = hashlib.sha256()
    files: list[str] = []
    source_sizes: list[list[int]] = []

    with open(frames_path, "xb") as f:
        for path in paths:
            with Image.open(path) as im:
                src_w, src_h = im.size
                hwc = resize_and_pad_rgb(im, width=width, height=height)
            chw = np.ascontiguousarray(hwc.transpose(2, 0, 1))
            raw = chw.tobytes()
            f.write(raw)
            hasher.update(raw)
            files.append(path.name)
            source_sizes.append([int(src_w), int(src_h)])

    index = {
        "frames": len(files),
        "shape": [3, int(height), int(width)],
        "sha256": hasher.hexdigest(),
        "meta": {
            "video": split_name,
            "split": split_name,
            "width": int(width),
            "height": int(height),
            "fps": float(fps),
            "resampling": "lanczos",
            "files": files,
            "source_sizes": source_sizes,
        },
    }
    index_bytes = json.dumps(index, indent=1, sort_keys=True).encode("utf-8")
    (out_dir / INDEX).write_bytes(index_bytes)
    return index, index_bytes


def verify_div2k_dataset(root: Path) -> str:
    """Verify root ``index.json`` and every split's ``frames.u8`` sha256; return ``hash12``."""
    top_path = root / INDEX
    if not top_path.is_file():
        raise FileNotFoundError(f"missing root index: {top_path}")
    top_bytes = top_path.read_bytes()
    hash12 = hashlib.sha256(top_bytes).hexdigest()[:12]
    top = json.loads(top_bytes.decode("utf-8"))
    if top.get("format") != "u8":
        raise ValueError(f"{top_path} has format {top.get('format')!r}, expected 'u8'")

    width = int(top["width"])
    height = int(top["height"])
    videos = top["videos"]
    if not isinstance(videos, dict) or not videos:
        raise ValueError(f"{top_path} has no videos")

    for split_name, entry in videos.items():
        if entry.get("format") != "u8":
            raise ValueError(
                f"split {split_name!r} has format {entry.get('format')!r}, expected 'u8'"
            )
        split_dir = root / split_name
        split_index_path = split_dir / INDEX
        split_index_bytes = split_index_path.read_bytes()
        actual_idx_sha = hashlib.sha256(split_index_bytes).hexdigest()
        if actual_idx_sha != entry["index_sha256"]:
            raise ValueError(
                f"{split_index_path} sha256 {actual_idx_sha} != {entry['index_sha256']}"
            )
        split_index = json.loads(split_index_bytes.decode("utf-8"))
        n_frames = int(split_index["frames"])
        if n_frames != int(entry["frames"]):
            raise ValueError(
                f"{split_index_path} frames {n_frames} != top entry {entry['frames']}"
            )
        shape = split_index["shape"]
        if shape != [3, height, width]:
            raise ValueError(
                f"{split_index_path} shape {shape} != {[3, height, width]}"
            )
        frames_path = split_dir / FRAMES
        expected_bytes = n_frames * 3 * height * width
        actual_bytes = frames_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"{frames_path} has {actual_bytes} bytes, expected {expected_bytes}"
            )
        actual_sha = _sha256_file(frames_path)
        if actual_sha != split_index["sha256"]:
            raise ValueError(
                f"{frames_path} sha256 {actual_sha} != {split_index['sha256']}"
            )

    parts = root.name.rsplit("-", 1)
    if len(parts) == 2 and len(parts[1]) == 12 and parts[0].startswith("div2k-"):
        if parts[1] != hash12:
            raise ValueError(
                f"directory suffix {parts[1]!r} does not match index hash12 {hash12!r}"
            )
    return hash12


def prepare_div2k(
    src: Path,
    out_dir: Path,
    *,
    width: int = DIV2K_WIDTH,
    height: int = DIV2K_HEIGHT,
    fps: float = DIV2K_FPS,
    train_dir: str = DIV2K_TRAIN_DIR,
    valid_dir: str = DIV2K_VALID_DIR,
    prefix: str | None = None,
    verify: bool = True,
) -> Path:
    """Pack ``DIV2K_train_HR`` and ``DIV2K_valid_HR`` into ``out_dir/div2k-<H>p-<hash12>``."""
    if width < 2 or height < 2:
        raise ValueError(f"target size must be >= (2, 2), got {(width, height)}")
    if fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".div2k-staging-", dir=str(out_dir)))
    try:
        train_idx, train_bytes = _pack_split(
            src / train_dir,
            staging / "train",
            split_name="train",
            width=width,
            height=height,
            fps=fps,
        )
        valid_idx, valid_bytes = _pack_split(
            src / valid_dir,
            staging / "valid",
            split_name="valid",
            width=width,
            height=height,
            fps=fps,
        )
        top = {
            "format": "u8",
            "fps": float(fps),
            "width": int(width),
            "height": int(height),
            "videos": {
                "train": {
                    "format": "u8",
                    "frames": int(train_idx["frames"]),
                    "index_sha256": hashlib.sha256(train_bytes).hexdigest(),
                },
                "valid": {
                    "format": "u8",
                    "frames": int(valid_idx["frames"]),
                    "index_sha256": hashlib.sha256(valid_bytes).hexdigest(),
                },
            },
        }
        top_bytes = json.dumps(top, indent=1, sort_keys=True).encode("utf-8")
        (staging / INDEX).write_bytes(top_bytes)
        hash12 = hashlib.sha256(top_bytes).hexdigest()[:12]

        base_prefix = prefix if prefix is not None else f"div2k-{int(height)}p"
        final_dir = out_dir / f"{base_prefix}-{hash12}"
        if final_dir.exists():
            raise FileExistsError(final_dir)
        os.rename(staging, final_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    if verify:
        verify_div2k_dataset(final_dir)
    return final_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("/nas/datasets/div2k"),
        help="Root containing DIV2K_train_HR and DIV2K_valid_HR",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Parent directory where div2k-720p-<hash12> will be created",
    )
    parser.add_argument("--width", type=int, default=DIV2K_WIDTH)
    parser.add_argument("--height", type=int, default=DIV2K_HEIGHT)
    parser.add_argument("--fps", type=float, default=DIV2K_FPS)
    parser.add_argument("--train-dir", default=DIV2K_TRAIN_DIR)
    parser.add_argument("--valid-dir", default=DIV2K_VALID_DIR)
    parser.add_argument("--prefix", default=None)
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify sha256 digests after packing",
    )
    parser.add_argument(
        "--verify-only",
        type=Path,
        default=None,
        help="Verify an existing finalized div2k dataset directory and exit",
    )
    args = parser.parse_args()
    if args.verify_only is not None:
        hash12 = verify_div2k_dataset(args.verify_only)
        print(f"verified {args.verify_only} ({hash12})")
        return
    if args.out_dir is None:
        parser.error("--out-dir is required unless --verify-only is set")
    final_dir = prepare_div2k(
        args.src,
        args.out_dir,
        width=args.width,
        height=args.height,
        fps=args.fps,
        train_dir=args.train_dir,
        valid_dir=args.valid_dir,
        prefix=args.prefix,
        verify=args.verify,
    )
    print(final_dir)


if __name__ == "__main__":
    main()
