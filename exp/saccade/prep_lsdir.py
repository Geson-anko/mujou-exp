"""Prepare LSDIR + DIV2K HR RGB PNGs into a deterministic black-bar-free 720p dataset.

Runs under Python 3.12+ with stdlib, Pillow, and NumPy only (no ``torch`` or
``exp.*`` imports) so it can execute directly on storage hosts (e.g. ``std-00``)
outside training containers.

Layout produced under ``<out_dir>/lsdir-720p-<hash12>/``:

- ``train/``: ``jpeg_pack`` (``frames.jpack`` + ``offsets.i64`` + ``index.json``)
  from LSDIR ``train/HR`` (84,991 images, sorted deterministically by relative path).
- ``div2k_train/``: ``jpeg_pack`` from ``DIV2K_train_HR`` (800 images, identical
  codec and preprocessing to ``train/`` for unconfounded dataset-size controls).
- ``valid/``: ``u8`` lossless (``frames.u8`` + ``index.json``) from
  ``DIV2K_valid_HR`` (100 held-out evaluation images).
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import struct
import tempfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

__all__ = [
    "DIV2K_TRAIN_DIR",
    "DIV2K_VALID_DIR",
    "FRAMES",
    "INDEX",
    "JPEG_OFFSETS",
    "JPEG_PACK",
    "LSDIR_FPS",
    "LSDIR_HEIGHT",
    "LSDIR_QUALITY",
    "LSDIR_WIDTH",
    "crop_and_resize_rgb",
    "main",
    "prepare_lsdir",
    "verify_lsdir_dataset",
]

LSDIR_WIDTH = 1280
LSDIR_HEIGHT = 720
LSDIR_FPS = 1.0
LSDIR_QUALITY = 92
DIV2K_TRAIN_DIR = "DIV2K_train_HR"
DIV2K_VALID_DIR = "DIV2K_valid_HR"
FRAMES = "frames.u8"
JPEG_PACK = "frames.jpack"
JPEG_OFFSETS = "offsets.i64"
INDEX = "index.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def crop_and_resize_rgb(
    image: Image.Image,
    width: int = LSDIR_WIDTH,
    height: int = LSDIR_HEIGHT,
) -> np.ndarray:
    """Aspect-preserving cover-scale LANCZOS resize + centered crop to ``(height, width, 3)`` uint8.

    Guarantees zero black padding while preserving upright orientation for all
    landscape, portrait, and sub-720p source images.
    """
    if width < 2 or height < 2:
        raise ValueError(f"target size must be >= (2, 2), got {(width, height)}")
    rgb = image.convert("RGB")
    src_w, src_h = rgb.size
    if src_w < 1 or src_h < 1:
        raise ValueError(f"source image has invalid size {(src_w, src_h)}")

    scale = max(float(width) / float(src_w), float(height) / float(src_h))
    new_w = max(width, round(src_w * scale))
    new_h = max(height, round(src_h * scale))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

    left = (new_w - width) // 2
    top = (new_h - height) // 2
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


def _list_pngs(src_dir: Path, *, limit: int | None = None) -> list[tuple[Path, str]]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"source image directory not found: {src_dir}")
    items: list[tuple[Path, str]] = []
    for dirpath, _dirnames, filenames in os.walk(src_dir, followlinks=True):
        dir_p = Path(dirpath)
        for name in filenames:
            if name.lower().endswith(".png"):
                full = dir_p / name
                rel = full.relative_to(src_dir).as_posix()
                items.append((full, rel))
    if not items:
        raise ValueError(f"no PNG files found in {src_dir}")
    items.sort(key=lambda pair: pair[1])
    if limit is not None:
        items = items[:limit]
    return items


def _encode_jpeg_worker(
    task: tuple[str, str, int, int, int],
) -> tuple[str, int, int, bytes]:
    path_str, rel_path, width, height, quality = task
    with Image.open(path_str) as im:
        src_w, src_h = im.size
        hwc = crop_and_resize_rgb(im, width=width, height=height)
    buf = io.BytesIO()
    Image.fromarray(hwc, mode="RGB").save(buf, format="JPEG", quality=quality)
    return rel_path, int(src_w), int(src_h), buf.getvalue()


def _iter_encoded_jpegs(
    items: list[tuple[Path, str]],
    *,
    width: int,
    height: int,
    quality: int,
    workers: int,
) -> Iterator[tuple[str, int, int, bytes]]:
    tasks = [(str(path), rel, width, height, quality) for path, rel in items]
    if workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            yield _encode_jpeg_worker(task)
        return

    batch_size = max(256, workers * 64)
    chunk_size = max(1, min(32, batch_size // workers))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(tasks), batch_size):
            batch = tasks[start : start + batch_size]
            yield from pool.map(_encode_jpeg_worker, batch, chunksize=chunk_size)


def _pack_jpeg_split(
    src_dir: Path,
    out_dir: Path,
    *,
    split_name: str,
    width: int,
    height: int,
    fps: float,
    quality: int,
    workers: int,
    limit: int | None,
) -> tuple[dict[str, Any], bytes]:
    items = _list_pngs(src_dir, limit=limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_path = out_dir / JPEG_PACK
    hasher = hashlib.sha256()
    offsets: list[int] = [0]
    files: list[str] = []
    source_sizes: list[list[int]] = []

    with open(pack_path, "xb") as f:
        for rel, src_w, src_h, jpg_bytes in _iter_encoded_jpegs(
            items, width=width, height=height, quality=quality, workers=workers
        ):
            f.write(jpg_bytes)
            hasher.update(jpg_bytes)
            offsets.append(offsets[-1] + len(jpg_bytes))
            files.append(rel)
            source_sizes.append([src_w, src_h])

    offsets_bytes = struct.pack(f"<{len(offsets)}q", *offsets)
    (out_dir / JPEG_OFFSETS).write_bytes(offsets_bytes)
    offsets_sha256 = hashlib.sha256(offsets_bytes).hexdigest()

    index = {
        "format": "jpeg_pack",
        "frames": len(files),
        "shape": [3, int(height), int(width)],
        "quality": int(quality),
        "pack_bytes": offsets[-1],
        "pack_sha256": hasher.hexdigest(),
        "offsets_sha256": offsets_sha256,
        "meta": {
            "video": split_name,
            "split": split_name,
            "width": int(width),
            "height": int(height),
            "fps": float(fps),
            "resampling": "lanczos",
            "crop": "cover_center",
            "files": files,
            "source_sizes": source_sizes,
        },
    }
    index_bytes = json.dumps(index, indent=1, sort_keys=True).encode("utf-8")
    (out_dir / INDEX).write_bytes(index_bytes)
    return index, index_bytes


def _pack_u8_split(
    src_dir: Path,
    out_dir: Path,
    *,
    split_name: str,
    width: int,
    height: int,
    fps: float,
    limit: int | None,
) -> tuple[dict[str, Any], bytes]:
    items = _list_pngs(src_dir, limit=limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_path = out_dir / FRAMES
    hasher = hashlib.sha256()
    files: list[str] = []
    source_sizes: list[list[int]] = []

    with open(frames_path, "xb") as f:
        for path, rel in items:
            with Image.open(path) as im:
                src_w, src_h = im.size
                hwc = crop_and_resize_rgb(im, width=width, height=height)
            chw = np.ascontiguousarray(hwc.transpose(2, 0, 1))
            raw = chw.tobytes()
            f.write(raw)
            hasher.update(raw)
            files.append(rel)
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
            "crop": "cover_center",
            "files": files,
            "source_sizes": source_sizes,
        },
    }
    index_bytes = json.dumps(index, indent=1, sort_keys=True).encode("utf-8")
    (out_dir / INDEX).write_bytes(index_bytes)
    return index, index_bytes


def _verify_jpeg_pack_split(
    split_dir: Path, split_index: dict[str, Any], n_frames: int
) -> None:
    if split_index.get("format") != "jpeg_pack":
        raise ValueError(
            f"{split_dir / INDEX} has format {split_index.get('format')!r}, "
            "expected 'jpeg_pack'"
        )
    pack_path = split_dir / JPEG_PACK
    offsets_path = split_dir / JPEG_OFFSETS
    pack_bytes = int(split_index["pack_bytes"])
    actual_pack = pack_path.stat().st_size
    if actual_pack != pack_bytes:
        raise ValueError(
            f"{pack_path} has {actual_pack} bytes, index says {pack_bytes}"
        )
    expected_offsets_bytes = (n_frames + 1) * 8
    actual_offsets = offsets_path.stat().st_size
    if actual_offsets != expected_offsets_bytes:
        raise ValueError(
            f"{offsets_path} has {actual_offsets} bytes, expected {expected_offsets_bytes}"
        )
    offsets = np.fromfile(offsets_path, dtype="<i8")
    if offsets.shape != (n_frames + 1,):
        raise ValueError(
            f"{offsets_path} has {offsets.shape} elements, expected ({n_frames + 1},)"
        )
    if int(offsets[0]) != 0 or int(offsets[-1]) != pack_bytes:
        raise ValueError(
            f"{offsets_path} endpoints ({int(offsets[0])}, {int(offsets[-1])}) "
            f"do not match (0, {pack_bytes})"
        )
    if n_frames > 0 and bool(np.any(offsets[1:] < offsets[:-1])):
        raise ValueError(f"{offsets_path} offsets are not monotonic")

    actual_pack_sha = _sha256_file(pack_path)
    if actual_pack_sha != split_index["pack_sha256"]:
        raise ValueError(
            f"{pack_path} sha256 {actual_pack_sha} != {split_index['pack_sha256']}"
        )
    actual_offsets_sha = _sha256_file(offsets_path)
    if actual_offsets_sha != split_index["offsets_sha256"]:
        raise ValueError(
            f"{offsets_path} sha256 {actual_offsets_sha} != "
            f"{split_index['offsets_sha256']}"
        )


def _verify_u8_split(
    split_dir: Path, split_index: dict[str, Any], n_frames: int, width: int, height: int
) -> None:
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


def verify_lsdir_dataset(root: Path) -> str:
    """Verify root ``index.json`` and every split's sha256 digests; return ``hash12``."""
    top_path = root / INDEX
    if not top_path.is_file():
        raise FileNotFoundError(f"missing root index: {top_path}")
    top_bytes = top_path.read_bytes()
    hash12 = hashlib.sha256(top_bytes).hexdigest()[:12]
    top = json.loads(top_bytes.decode("utf-8"))

    width = int(top["width"])
    height = int(top["height"])
    videos = top["videos"]
    if not isinstance(videos, dict) or not videos:
        raise ValueError(f"{top_path} has no videos")

    for split_name, entry in videos.items():
        fmt = entry.get("format", top.get("format"))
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
        if fmt == "jpeg_pack":
            _verify_jpeg_pack_split(split_dir, split_index, n_frames)
        elif fmt == "u8":
            _verify_u8_split(split_dir, split_index, n_frames, width, height)
        else:
            raise ValueError(f"split {split_name!r} has unsupported format {fmt!r}")

    parts = root.name.rsplit("-", 1)
    if len(parts) == 2 and len(parts[1]) == 12 and parts[0].startswith("lsdir-"):
        if parts[1] != hash12:
            raise ValueError(
                f"directory suffix {parts[1]!r} does not match index hash12 {hash12!r}"
            )
    return hash12


def prepare_lsdir(
    lsdir_src: Path,
    div2k_src: Path,
    out_dir: Path,
    *,
    width: int = LSDIR_WIDTH,
    height: int = LSDIR_HEIGHT,
    fps: float = LSDIR_FPS,
    quality: int = LSDIR_QUALITY,
    workers: int = 1,
    limit: int | None = None,
    div2k_train_dir: str = DIV2K_TRAIN_DIR,
    div2k_valid_dir: str = DIV2K_VALID_DIR,
    prefix: str | None = None,
    verify: bool = True,
) -> Path:
    """Pack LSDIR train, DIV2K train, and DIV2K valid into ``out_dir/lsdir-<H>p-<hash12>``."""
    if width < 2 or height < 2:
        raise ValueError(f"target size must be >= (2, 2), got {(width, height)}")
    if fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps!r}")
    if not (1 <= quality <= 100):
        raise ValueError(f"JPEG quality must lie in [1, 100], got {quality}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1 when set, got {limit}")

    out_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".lsdir-staging-", dir=str(out_dir)))
    os.chmod(staging, 0o755)
    try:
        train_idx, train_bytes = _pack_jpeg_split(
            lsdir_src,
            staging / "train",
            split_name="train",
            width=width,
            height=height,
            fps=fps,
            quality=quality,
            workers=workers,
            limit=limit,
        )
        div2k_train_idx, div2k_train_bytes = _pack_jpeg_split(
            div2k_src / div2k_train_dir,
            staging / "div2k_train",
            split_name="div2k_train",
            width=width,
            height=height,
            fps=fps,
            quality=quality,
            workers=workers,
            limit=limit,
        )
        valid_idx, valid_bytes = _pack_u8_split(
            div2k_src / div2k_valid_dir,
            staging / "valid",
            split_name="valid",
            width=width,
            height=height,
            fps=fps,
            limit=limit,
        )
        top = {
            "format": "mixed",
            "fps": float(fps),
            "width": int(width),
            "height": int(height),
            "quality": int(quality),
            "videos": {
                "train": {
                    "format": "jpeg_pack",
                    "frames": int(train_idx["frames"]),
                    "index_sha256": hashlib.sha256(train_bytes).hexdigest(),
                },
                "div2k_train": {
                    "format": "jpeg_pack",
                    "frames": int(div2k_train_idx["frames"]),
                    "index_sha256": hashlib.sha256(div2k_train_bytes).hexdigest(),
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

        base_prefix = prefix if prefix is not None else f"lsdir-{int(height)}p"
        final_dir = out_dir / f"{base_prefix}-{hash12}"
        if final_dir.exists():
            raise FileExistsError(final_dir)
        os.rename(staging, final_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    if verify:
        verify_lsdir_dataset(final_dir)
    return final_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lsdir-src",
        type=Path,
        default=Path("/nas/datasets/lsdir/train/HR"),
        help="Root containing LSDIR train HR PNG subdirectories",
    )
    parser.add_argument(
        "--div2k-src",
        type=Path,
        default=Path("/nas/datasets/div2k"),
        help="Root containing DIV2K_train_HR and DIV2K_valid_HR",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Parent directory where lsdir-720p-<hash12> will be created",
    )
    parser.add_argument("--width", type=int, default=LSDIR_WIDTH)
    parser.add_argument("--height", type=int, default=LSDIR_HEIGHT)
    parser.add_argument("--fps", type=float, default=LSDIR_FPS)
    parser.add_argument("--quality", type=int, default=LSDIR_QUALITY)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, os.cpu_count() or 1),
        help="Parallel worker processes for JPEG encoding",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max images per split (for smoke tests)",
    )
    parser.add_argument("--div2k-train-dir", default=DIV2K_TRAIN_DIR)
    parser.add_argument("--div2k-valid-dir", default=DIV2K_VALID_DIR)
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
        help="Verify an existing finalized lsdir dataset directory and exit",
    )
    args = parser.parse_args()
    if args.verify_only is not None:
        hash12 = verify_lsdir_dataset(args.verify_only)
        print(f"verified {args.verify_only} ({hash12})")
        return
    if args.out_dir is None:
        parser.error("--out-dir is required unless --verify-only is set")
    final_dir = prepare_lsdir(
        args.lsdir_src,
        args.div2k_src,
        args.out_dir,
        width=args.width,
        height=args.height,
        fps=args.fps,
        quality=args.quality,
        workers=args.workers,
        limit=args.limit,
        div2k_train_dir=args.div2k_train_dir,
        div2k_valid_dir=args.div2k_valid_dir,
        prefix=args.prefix,
        verify=args.verify,
    )
    print(final_dir)


if __name__ == "__main__":
    main()
