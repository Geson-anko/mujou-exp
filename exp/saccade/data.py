"""480p Walking Tours data supply, validation, and Mode A/B/C video sources.

Unifies all 10 Walking Tours videos to 16:9 ``854 x 480`` RGB uint8 at 10 fps
(``Wildlife`` upscaled from ``640 x 360`` with bicubic filtering) and provides
three reader modes behind a single ``VideoFrameSource`` protocol:

- **Mode A** (``RawMP4Source``): on-the-fly ``ffmpeg_frames`` pipe from raw
  ``.mp4`` files (0 GB extra storage).
- **Mode B** (``TranscodedMP4Source``): pre-transcoded 10 fps ``854 x 480``
  H.264 ``.mp4`` (``libx264 -crf 14 -preset veryfast -g 10``) + ``ffmpeg``.
- **Mode C** (``JpegPackReader`` / ``JpegPackWriter``): indexed binary JPEG
  pack (``frames.jpack`` + ``offsets.i64`` + ``index.json``) encoded and decoded
  with Pillow (``PIL.Image``) for O(1) frame-exact seeking under free-threaded
  Python (``Py_GIL_DISABLED``) without importing ``torchvision``.
"""

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image
from torch import Tensor

from exp.lib.rundir import EnvError
from exp.lib.tours.walking_tours import (
    MANIFEST as LIB_MANIFEST,
    data_version,
    manifest_entry,
)
from exp.lib.video_io import (
    INDEX,
    U8Reader,
    U8Writer,
    ffmpeg_frames,
    ffmpeg_version,
    sha256_file,
)

__all__ = [
    "DATA_ENV",
    "FPS",
    "FRAME_DT",
    "FRAME_HEIGHT",
    "FRAME_SHAPE",
    "FRAME_WIDTH",
    "HELD_OUT_DEFAULT",
    "JPEG_OFFSETS",
    "JPEG_PACK",
    "JPEG_QUALITY",
    "MANIFEST",
    "MP4_FILE",
    "JpegPackReader",
    "JpegPackWriter",
    "RawMP4Source",
    "SyntheticVideoSource",
    "TranscodedMP4Source",
    "U8FrameSource",
    "VideoFrameSource",
    "cache_eval_clips",
    "div2k_data_root",
    "eval_clip_starts",
    "extract_eval_clips",
    "finalize_dataset",
    "list_dataset_videos",
    "list_manifest_videos",
    "load_eval_clips",
    "lsdir_data_root",
    "main",
    "open_video_source",
    "prepare_video",
    "projected_dataset_frames",
    "saccade_ffmpeg_filter",
    "tours_data_root",
    "train_videos",
    "transcode_video",
    "validate_manifest_file",
]

DATA_ENV = "MUJOU_EXP_DATA"
FRAME_WIDTH = 854
FRAME_HEIGHT = 480
FRAME_SHAPE: tuple[int, int, int] = (3, FRAME_HEIGHT, FRAME_WIDTH)
FPS = 10.0
FRAME_DT = 1.0 / FPS
HELD_OUT_DEFAULT = "Zurich"
MANIFEST = LIB_MANIFEST

JPEG_PACK = "frames.jpack"
JPEG_OFFSETS = "offsets.i64"
JPEG_QUALITY = 95
MP4_FILE = "frames.mp4"
DATASET_PREFIX = "saccade-"

_SLICE_CLUSTER_GAP = 64

_REPO = Path(__file__).resolve().parents[2]


class VideoFrameSource(Protocol):
    """Protocol for random-access and sequential uint8 ``(3, H, W)`` video sources."""

    def __len__(self) -> int:
        """Total number of frames in the video."""
        ...

    def iter_from(self, start_frame: int = 0) -> Iterator[Tensor]:
        """Yield consecutive ``(3, H, W)`` uint8 CPU frames from ``start_frame``."""
        ...

    def read_slice(self, indices: Sequence[int]) -> Tensor:
        """Read specific frame ``indices`` into a ``(len(indices), 3, H, W)`` uint8 CPU tensor."""
        ...


def tours_data_root(data_version_name: str) -> Path:
    """Resolve ``$MUJOU_EXP_DATA/<data_version_name>`` or ``.fleet/data/<data_version_name>``.

    Raises:
        EnvError: The resolved directory has no ``index.json``.
    """
    base = Path(os.environ.get(DATA_ENV, _REPO / ".fleet" / "data"))
    root = base / data_version_name
    if not (root / INDEX).is_file():
        raise EnvError(
            f"no prepared Walking Tours at {root}: copy {data_version_name} there "
            f"or set {DATA_ENV} to its parent"
        )
    return root


def div2k_data_root(data_version_name: str) -> Path:
    """Resolve ``$MUJOU_EXP_DATA/<data_version_name>`` or ``.fleet/data/<data_version_name>``.

    Raises:
        EnvError: The resolved directory has no ``index.json``.
    """
    base = Path(os.environ.get(DATA_ENV, _REPO / ".fleet" / "data"))
    root = base / data_version_name
    if not (root / INDEX).is_file():
        raise EnvError(
            f"no prepared DIV2K dataset at {root}: copy {data_version_name} there "
            f"or set {DATA_ENV} to its parent"
        )
    return root


def lsdir_data_root(data_version: str = "lsdir-720p") -> Path:
    """Resolve ``$MUJOU_EXP_DATA/<data_version>`` or ``.fleet/data/<data_version>``.

    Raises:
        EnvError: The resolved directory has no ``index.json``.
    """
    base = Path(os.environ.get(DATA_ENV, _REPO / ".fleet" / "data"))
    root = base / data_version
    if not (root / INDEX).is_file():
        raise EnvError(
            f"no prepared LSDIR dataset at {root}: copy {data_version} there "
            f"or set {DATA_ENV} to its parent"
        )
    return root


def list_manifest_videos(manifest: Path = MANIFEST, *, status: str = "ok") -> list[str]:
    """Return sorted video names in ``manifest`` matching ``status``."""
    entries: dict[str, Any] = json.loads(manifest.read_text())["videos"]
    return sorted(name for name, entry in entries.items() if entry["status"] == status)


def projected_dataset_frames(manifest: Path = MANIFEST, *, fps: float = FPS) -> int:
    """Return total projected frames across all ``ok`` videos in ``manifest``."""
    entries: dict[str, Any] = json.loads(manifest.read_text())["videos"]
    return sum(
        round(float(entry["duration"]) * fps)
        for entry in entries.values()
        if entry["status"] == "ok"
    )


def validate_manifest_file(
    video: str, src: Path, manifest: Path = MANIFEST
) -> tuple[Path, dict[str, Any]]:
    """Validate ``video`` against ``manifest`` and verify its file size under ``src``.

    Raises:
        ValueError: ``video`` is missing/excluded or file size differs from manifest.
        FileNotFoundError: Source video file does not exist.
    """
    entry = manifest_entry(video, manifest)
    path = src / entry["file"]
    if not path.is_file():
        raise FileNotFoundError(f"source video not found: {path}")
    actual_bytes = path.stat().st_size
    if actual_bytes != entry["bytes"]:
        raise ValueError(
            f"{path} has {actual_bytes} bytes, the manifest says {entry['bytes']}: "
            "incomplete or another file"
        )
    return path, entry


def saccade_ffmpeg_filter(
    src_width: int,
    src_height: int,
    *,
    fps: float = FPS,
    target_width: int = FRAME_WIDTH,
    target_height: int = FRAME_HEIGHT,
) -> str:
    """Build the ffmpeg ``-vf`` string unifying resolution to ``target_width x target_height``.

    Native ``854 x 480`` videos use ``fps=10`` only; ``Wildlife`` (``640 x 360``)
    or any non-matching size scales with ``flags=bicubic``.
    """
    if src_width < 2 or src_height < 2 or target_width < 2 or target_height < 2:
        raise ValueError(
            f"invalid dimensions: src={(src_width, src_height)}, "
            f"target={(target_width, target_height)}"
        )
    if not (0.0 < fps < math.inf):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if (src_width, src_height) == (target_width, target_height):
        return f"fps={fps:g}"
    return f"fps={fps:g},scale={target_width}:{target_height}:flags=bicubic"


@contextmanager
def _close_iter(it: Iterator[Tensor]) -> Iterator[Iterator[Tensor]]:
    try:
        yield it
    finally:
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
            close_fn()


def _validate_start_frame(start_frame: int, total: int) -> None:
    if start_frame < 0 or start_frame > total:
        raise ValueError(f"start_frame must lie in [0, {total}], got {start_frame}")


def _validate_indices(indices: Sequence[int], total: int) -> None:
    for idx in indices:
        if idx < 0 or idx >= total:
            raise IndexError(f"frame index {idx} out of range [0, {total})")


class RawMP4Source:
    """Mode A: on-the-fly decoding from raw ``.mp4`` via ``ffmpeg_frames``."""

    def __init__(
        self,
        path: Path,
        *,
        num_frames: int,
        fps: float = FPS,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
        src_width: int | None = None,
        src_height: int | None = None,
        threads: int = 4,
        exact_seek: bool = False,
    ) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"video file not found: {path}")
        if num_frames < 0:
            raise ValueError(f"num_frames must be >= 0, got {num_frames}")
        self._path = path
        self._num_frames = int(num_frames)
        self._fps = float(fps)
        self._width = int(width)
        self._height = int(height)
        self._src_width = int(width if src_width is None else src_width)
        self._src_height = int(height if src_height is None else src_height)
        self._threads = int(threads)
        self._exact_seek = bool(exact_seek)
        self._vf = saccade_ffmpeg_filter(
            self._src_width,
            self._src_height,
            fps=self._fps,
            target_width=self._width,
            target_height=self._height,
        )

    @classmethod
    def from_manifest(
        cls,
        video: str,
        src: Path,
        *,
        fps: float = FPS,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
        threads: int = 4,
        exact_seek: bool = False,
        manifest: Path = MANIFEST,
    ) -> RawMP4Source:
        """Construct ``RawMP4Source`` from ``manifest.json`` metadata."""
        path, entry = validate_manifest_file(video, src, manifest=manifest)
        num_frames = round(float(entry["duration"]) * fps)
        return cls(
            path,
            num_frames=num_frames,
            fps=fps,
            width=width,
            height=height,
            src_width=int(entry["width"]),
            src_height=int(entry["height"]),
            threads=threads,
            exact_seek=exact_seek,
        )

    def __len__(self) -> int:
        return self._num_frames

    def iter_from(self, start_frame: int = 0) -> Iterator[Tensor]:
        """Yield ``(3, H, W)`` uint8 CPU frames from ``start_frame``."""
        _validate_start_frame(start_frame, self._num_frames)
        if start_frame == self._num_frames:
            return iter(())
        if start_frame == 0 or not self._exact_seek:
            start_sec = start_frame / self._fps if start_frame > 0 else 0.0
            gen = ffmpeg_frames(
                self._path,
                fps=self._fps,
                width=self._width,
                height=self._height,
                start=start_sec,
                threads=self._threads,
                vf=self._vf,
            )
            return gen
        return self._iter_skip(start_frame)

    def _iter_skip(self, start_frame: int) -> Iterator[Tensor]:
        gen = ffmpeg_frames(
            self._path,
            fps=self._fps,
            width=self._width,
            height=self._height,
            start=0.0,
            threads=self._threads,
            vf=self._vf,
        )
        with closing(gen):
            for idx, frame in enumerate(gen):
                if idx >= start_frame:
                    yield frame

    def read_slice(self, indices: Sequence[int]) -> Tensor:
        """Read ``indices`` into ``(len(indices), 3, H, W)`` uint8 CPU tensor."""
        _validate_indices(indices, self._num_frames)
        if not indices:
            return torch.empty((0, 3, self._height, self._width), dtype=torch.uint8)
        wanted = set(indices)
        max_idx = max(wanted)
        min_idx = 0 if self._exact_seek else min(wanted)
        collected: dict[int, Tensor] = {}
        start_sec = min_idx / self._fps if min_idx > 0 else 0.0
        gen = ffmpeg_frames(
            self._path,
            fps=self._fps,
            width=self._width,
            height=self._height,
            start=start_sec,
            threads=self._threads,
            vf=self._vf,
        )
        with closing(gen):
            for offset, frame in enumerate(gen):
                frame_idx = min_idx + offset
                if frame_idx in wanted:
                    collected[frame_idx] = frame
                if frame_idx >= max_idx:
                    break
        missing = [idx for idx in indices if idx not in collected]
        if missing:
            raise RuntimeError(
                f"failed to decode frame(s) {missing[:4]} from {self._path}"
            )
        return torch.stack([collected[idx] for idx in indices])


class TranscodedMP4Source:
    """Mode B: pre-transcoded 10 fps ``854 x 480`` H.264 ``.mp4`` reader."""

    def __init__(
        self,
        directory_or_mp4: Path,
        *,
        num_frames: int | None = None,
        fps: float = FPS,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
        gop: int = 10,
        threads: int = 4,
    ) -> None:
        if directory_or_mp4.is_dir():
            directory = directory_or_mp4
            self.index: dict[str, Any] = json.loads((directory / INDEX).read_text())
            self._path = directory / self.index.get("file", MP4_FILE)
            c, h, w = self.index["shape"]
            if c != 3:
                raise ValueError(f"expected 3 channels in {directory}, got {c}")
            self._num_frames = int(self.index["frames"])
            self._fps = float(self.index["fps"])
            self._width = int(w)
            self._height = int(h)
            self._gop = int(self.index.get("gop", gop))
        else:
            if num_frames is None:
                raise ValueError(
                    "num_frames is required when opening a raw transcoded .mp4 path"
                )
            self._path = directory_or_mp4
            self.index = {}
            self._num_frames = int(num_frames)
            self._fps = float(fps)
            self._width = int(width)
            self._height = int(height)
            self._gop = int(gop)
        if not self._path.is_file():
            raise FileNotFoundError(f"transcoded video not found: {self._path}")
        self._threads = int(threads)

    def __len__(self) -> int:
        return self._num_frames

    def iter_from(self, start_frame: int = 0) -> Iterator[Tensor]:
        """Yield ``(3, H, W)`` uint8 CPU frames from ``start_frame``."""
        _validate_start_frame(start_frame, self._num_frames)
        if start_frame == self._num_frames:
            return iter(())
        if start_frame == 0:
            return ffmpeg_frames(
                self._path,
                fps=self._fps,
                width=self._width,
                height=self._height,
                start=0.0,
                threads=self._threads,
                vf="null",
            )
        # Anchor seek on the preceding GOP keyframe so H.264 start is frame-exact.
        anchor = (start_frame // self._gop) * self._gop
        skip = start_frame - anchor
        return self._iter_anchored(anchor, skip)

    def _iter_anchored(self, anchor: int, skip: int) -> Iterator[Tensor]:
        gen = ffmpeg_frames(
            self._path,
            fps=self._fps,
            width=self._width,
            height=self._height,
            start=anchor / self._fps if anchor > 0 else 0.0,
            threads=self._threads,
            vf="null",
        )
        with closing(gen):
            for idx, frame in enumerate(gen):
                if idx >= skip:
                    yield frame

    def read_slice(self, indices: Sequence[int]) -> Tensor:
        """Read ``indices`` into ``(len(indices), 3, H, W)`` uint8 CPU tensor.

        Groups sorted unique indices into clusters with consecutive gap
        ``<= 64`` frames so sparse reads seek per cluster via ``iter_from``
        instead of scanning the entire video.
        """
        _validate_indices(indices, self._num_frames)
        if not indices:
            return torch.empty((0, 3, self._height, self._width), dtype=torch.uint8)
        sorted_unique = sorted(set(indices))
        clusters: list[tuple[int, int, set[int]]] = []
        c_start = sorted_unique[0]
        c_end = sorted_unique[0]
        c_wanted = {sorted_unique[0]}
        for idx in sorted_unique[1:]:
            if idx - c_end <= _SLICE_CLUSTER_GAP:
                c_end = idx
                c_wanted.add(idx)
            else:
                clusters.append((c_start, c_end, c_wanted))
                c_start = idx
                c_end = idx
                c_wanted = {idx}
        clusters.append((c_start, c_end, c_wanted))

        collected: dict[int, Tensor] = {}
        for c_start, c_end, c_wanted in clusters:
            with _close_iter(self.iter_from(c_start)) as gen:
                for offset, frame in enumerate(gen):
                    frame_idx = c_start + offset
                    if frame_idx in c_wanted:
                        collected[frame_idx] = frame
                    if frame_idx >= c_end:
                        break
        missing = [idx for idx in indices if idx not in collected]
        if missing:
            raise RuntimeError(
                f"failed to decode frame(s) {missing[:4]} from {self._path}"
            )
        return torch.stack([collected[idx] for idx in indices])


class JpegPackWriter:
    """Mode C writer: appends JPEG-encoded ``(3, H, W)`` frames into ``frames.jpack``,
    recording cumulative int64 byte offsets in ``offsets.i64`` and metadata in ``index.json``.
    """

    def __init__(
        self,
        directory: Path,
        shape: tuple[int, int, int] = FRAME_SHAPE,
        meta: Mapping[str, Any] | None = None,
        *,
        quality: int = JPEG_QUALITY,
    ) -> None:
        if len(shape) != 3 or shape[0] != 3 or shape[1] < 2 or shape[2] < 2:
            raise ValueError(f"expected shape (3, H, W), got {shape}")
        if not (1 <= quality <= 100):
            raise ValueError(f"JPEG quality must lie in [1, 100], got {quality}")
        directory.mkdir(parents=True, exist_ok=True)
        self._dir = directory
        self._shape = tuple(int(x) for x in shape)
        self._meta = dict(meta or {})
        self._quality = int(quality)
        self._file = open(directory / JPEG_PACK, "xb")
        self._hash = hashlib.sha256()
        self._offsets: list[int] = [0]
        self.frames = 0

    def append(self, frame: Tensor) -> None:
        """JPEG-encode and append one ``(3, H, W)`` uint8 CPU frame."""
        if (
            frame.dtype != torch.uint8
            or tuple(frame.shape) != self._shape
            or frame.device.type != "cpu"
        ):
            raise ValueError(
                f"expected uint8 CPU frame of shape {self._shape}, "
                f"got {frame.dtype} {tuple(frame.shape)} on {frame.device}"
            )
        hwc = frame.permute(1, 2, 0).contiguous().numpy()
        buf = io.BytesIO()
        Image.fromarray(hwc, mode="RGB").save(buf, format="JPEG", quality=self._quality)
        data = buf.getvalue()
        self._file.write(data)
        self._hash.update(data)
        self._offsets.append(self._offsets[-1] + len(data))
        self.frames += 1

    def close(self) -> dict[str, Any]:
        """Finalize ``frames.jpack``, write ``offsets.i64`` and ``index.json``."""
        self._file.close()
        offsets_bytes = struct.pack(f"<{len(self._offsets)}q", *self._offsets)
        offsets_path = self._dir / JPEG_OFFSETS
        offsets_path.write_bytes(offsets_bytes)
        offsets_sha256 = hashlib.sha256(offsets_bytes).hexdigest()
        index = {
            "format": "jpeg_pack",
            "frames": self.frames,
            "shape": list(self._shape),
            "quality": self._quality,
            "pack_bytes": self._offsets[-1],
            "pack_sha256": self._hash.hexdigest(),
            "offsets_sha256": offsets_sha256,
            "meta": self._meta,
        }
        (self._dir / INDEX).write_text(json.dumps(index, indent=1, sort_keys=True))
        return index

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
        else:
            self._file.close()


class JpegPackReader:
    """Mode C reader: memory-mapped ``frames.jpack`` + ``offsets.i64`` decoded with
    Pillow (``PIL.Image``) for O(1) frame-exact seeking.
    """

    def __init__(self, directory: Path) -> None:
        self._dir = directory
        self.index: dict[str, Any] = json.loads((directory / INDEX).read_text())
        if self.index.get("format") != "jpeg_pack":
            raise ValueError(
                f"{directory / INDEX} has format {self.index.get('format')!r}, "
                "expected 'jpeg_pack'"
            )
        c, h, w = self.index["shape"]
        self.shape: tuple[int, int, int] = (int(c), int(h), int(w))
        n = int(self.index["frames"])
        pack_bytes = int(self.index["pack_bytes"])
        pack_path = directory / JPEG_PACK
        offsets_path = directory / JPEG_OFFSETS

        actual_pack = pack_path.stat().st_size
        if actual_pack != pack_bytes:
            raise ValueError(
                f"{pack_path} has {actual_pack} bytes, index says {pack_bytes}"
            )
        expected_offsets_bytes = (n + 1) * 8
        actual_offsets = offsets_path.stat().st_size
        if actual_offsets != expected_offsets_bytes:
            raise ValueError(
                f"{offsets_path} has {actual_offsets} bytes, expected {expected_offsets_bytes}"
            )

        self._offsets = torch.from_file(
            str(offsets_path), shared=False, size=n + 1, dtype=torch.int64
        )
        if int(self._offsets[0]) != 0 or int(self._offsets[-1]) != pack_bytes:
            raise ValueError(
                f"{offsets_path} endpoints ({int(self._offsets[0])}, "
                f"{int(self._offsets[-1])}) do not match (0, {pack_bytes})"
            )
        if n > 0 and bool((self._offsets[1:] < self._offsets[:-1]).any()):
            raise ValueError(f"{offsets_path} offsets are not monotonic")

        if pack_bytes > 0:
            self._pack = torch.from_file(
                str(pack_path), shared=False, size=pack_bytes, dtype=torch.uint8
            )
        else:
            self._pack = torch.zeros(0, dtype=torch.uint8)
        self._n = n

    def __len__(self) -> int:
        return self._n

    def _decode_one(self, idx: int) -> Tensor:
        start = int(self._offsets[idx])
        end = int(self._offsets[idx + 1])
        raw = self._pack[start:end].numpy()
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im if im.mode == "RGB" else im.convert("RGB")
            arr = np.array(rgb, dtype=np.uint8, copy=True)
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def __getitem__(self, k: int | slice | Sequence[int] | Tensor) -> Tensor:
        if isinstance(k, int):
            idx = k if k >= 0 else self._n + k
            _validate_indices([idx], self._n)
            return self._decode_one(idx)
        if isinstance(k, slice):
            indices = list(range(*k.indices(self._n)))
            return self.read_slice(indices)
        if isinstance(k, Tensor):
            indices = [int(x) for x in k.tolist()]
            return self.read_slice(indices)
        return self.read_slice(list(k))

    def iter_from(self, start_frame: int = 0) -> Iterator[Tensor]:
        """Yield ``(3, H, W)`` uint8 CPU frames from ``start_frame`` (bit-exact)."""
        _validate_start_frame(start_frame, self._n)
        for idx in range(start_frame, self._n):
            yield self._decode_one(idx)

    def read_frame(self, index: int) -> Tensor:
        """Read a single frame ``index`` into a ``(3, H, W)`` uint8 CPU tensor."""
        idx = int(index)
        _validate_indices([idx], self._n)
        return self._decode_one(idx)

    def read_hwc_into(self, index: int, out_hwc: np.ndarray | Tensor) -> None:
        """Decode frame ``index`` directly into HWC uint8 buffer ``out_hwc``.

        ``out_hwc`` must be a writable CPU ``numpy.ndarray`` or ``torch.Tensor``
        with shape ``(H, W, 3)`` and dtype ``uint8``. Avoids CHW transposition
        and extra contiguous copies on CPU.
        """
        idx = int(index)
        _validate_indices([idx], self._n)
        _, h, w = self.shape
        expected_shape = (h, w, 3)

        if isinstance(out_hwc, Tensor):
            if (
                out_hwc.device.type != "cpu"
                or out_hwc.dtype != torch.uint8
                or tuple(out_hwc.shape) != expected_shape
            ):
                raise ValueError(
                    f"expected uint8 CPU out_hwc of shape {expected_shape}, "
                    f"got {out_hwc.dtype} {tuple(out_hwc.shape)} on {out_hwc.device}"
                )
            out_np = out_hwc.numpy()
        elif isinstance(out_hwc, np.ndarray):
            if out_hwc.dtype != np.uint8 or out_hwc.shape != expected_shape:
                raise ValueError(
                    f"expected uint8 out_hwc of shape {expected_shape}, "
                    f"got {out_hwc.dtype} {out_hwc.shape}"
                )
            out_np = out_hwc
        else:
            raise TypeError(
                "out_hwc must be a numpy.ndarray or torch.Tensor, "
                f"got {type(out_hwc).__name__}"
            )

        start = int(self._offsets[idx])
        end = int(self._offsets[idx + 1])
        raw = self._pack[start:end].numpy()
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im if im.mode == "RGB" else im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"decoded frame {idx} has shape {arr.shape}, expected {expected_shape}"
                )
            np.copyto(out_np, arr)

    def read_slice(self, indices: Sequence[int]) -> Tensor:
        """Read ``indices`` into ``(len(indices), 3, H, W)`` uint8 CPU tensor."""
        _validate_indices(indices, self._n)
        if not indices:
            return torch.empty((0, *self.shape), dtype=torch.uint8)
        return torch.stack([self._decode_one(idx) for idx in indices])

    def verify(self) -> None:
        """Verify ``frames.jpack`` and ``offsets.i64`` sha256 digests."""
        pack_sha = sha256_file(self._dir / JPEG_PACK)
        if pack_sha != self.index["pack_sha256"]:
            raise ValueError(
                f"{self._dir / JPEG_PACK} has sha256 {pack_sha}, "
                f"index says {self.index['pack_sha256']}"
            )
        offsets_sha = sha256_file(self._dir / JPEG_OFFSETS)
        if offsets_sha != self.index["offsets_sha256"]:
            raise ValueError(
                f"{self._dir / JPEG_OFFSETS} has sha256 {offsets_sha}, "
                f"index says {self.index['offsets_sha256']}"
            )


class U8FrameSource:
    """Lossless memory-mapped ``U8Writer`` reader implementing ``VideoFrameSource``."""

    def __init__(self, directory: Path) -> None:
        self._reader = U8Reader(directory)
        c, h, w = self._reader.shape
        if c != 3 or h < 2 or w < 2:
            raise ValueError(
                f"expected (3, H>=2, W>=2) frames in {directory}, got {self._reader.shape}"
            )
        self.index: dict[str, Any] = self._reader.index
        self.shape: tuple[int, int, int] = self._reader.shape

    def __len__(self) -> int:
        return len(self._reader)

    def __getitem__(self, k: int | slice | Sequence[int] | Tensor) -> Tensor:
        if isinstance(k, int):
            idx = k if k >= 0 else len(self) + k
            _validate_indices([idx], len(self))
            return self._reader[idx]
        if isinstance(k, slice):
            return self._reader[k]
        if isinstance(k, Tensor):
            return self.read_slice([int(x) for x in k.tolist()])
        return self.read_slice(list(k))

    def iter_from(self, start_frame: int = 0) -> Iterator[Tensor]:
        """Yield ``(3, H, W)`` uint8 CPU frames from ``start_frame`` via mmap view."""
        total = len(self)
        _validate_start_frame(start_frame, total)
        for idx in range(start_frame, total):
            yield self._reader[idx]

    def read_slice(self, indices: Sequence[int]) -> Tensor:
        """Read ``indices`` into ``(len(indices), 3, H, W)`` uint8 CPU tensor."""
        total = len(self)
        _validate_indices(indices, total)
        if not indices:
            return torch.empty((0, *self.shape), dtype=torch.uint8)
        idx_list = list(indices)
        start = idx_list[0]
        if idx_list[-1] - start + 1 == len(idx_list) and all(
            idx_list[i] == start + i for i in range(len(idx_list))
        ):
            # Contiguous range: return zero-copy mmap slice directly.
            return self._reader[start : start + len(idx_list)]
        return self._reader[torch.tensor(idx_list, dtype=torch.long)]

    def verify(self) -> None:
        """Verify ``frames.u8`` against the sha256 recorded in ``index.json``."""
        self._reader.verify()


class SyntheticVideoSource:
    """Deterministic in-memory ``VideoFrameSource`` for unit tests (no disk/video needed)."""

    def __init__(
        self,
        num_frames: int,
        *,
        height: int = FRAME_HEIGHT,
        width: int = FRAME_WIDTH,
        seed: int = 0,
    ) -> None:
        if num_frames < 0:
            raise ValueError(f"num_frames must be >= 0, got {num_frames}")
        if height < 2 or width < 2:
            raise ValueError(f"height and width must be >= 2, got {(height, width)}")
        self._num_frames = int(num_frames)
        self._height = int(height)
        self._width = int(width)
        self._seed = int(seed)
        # Prebuild smooth spatial basis so per-frame generation is fast and deterministic.
        y = torch.linspace(0.0, 1.0, self._height, dtype=torch.float32)[:, None]
        x = torch.linspace(0.0, 1.0, self._width, dtype=torch.float32)[None, :]
        self._x_grid = x.expand(self._height, self._width)
        self._y_grid = y.expand(self._height, self._width)

    def __len__(self) -> int:
        return self._num_frames

    def _frame(self, idx: int) -> Tensor:
        phase = (self._seed * 131 + idx * 17) % 256
        r = ((self._x_grid * 180.0 + phase) % 256.0).to(torch.uint8)
        g = ((self._y_grid * 180.0 + idx * 7 + self._seed * 19) % 256.0).to(torch.uint8)
        b = (
            ((self._x_grid + self._y_grid) * 90.0 + idx * 11 + self._seed * 29) % 256.0
        ).to(torch.uint8)
        return torch.stack([r, g, b], dim=0).contiguous()

    def iter_from(self, start_frame: int = 0) -> Iterator[Tensor]:
        """Yield ``(3, H, W)`` uint8 CPU frames from ``start_frame``."""
        _validate_start_frame(start_frame, self._num_frames)
        for idx in range(start_frame, self._num_frames):
            yield self._frame(idx)

    def read_slice(self, indices: Sequence[int]) -> Tensor:
        """Read ``indices`` into ``(len(indices), 3, H, W)`` uint8 CPU tensor."""
        _validate_indices(indices, self._num_frames)
        if not indices:
            return torch.empty((0, 3, self._height, self._width), dtype=torch.uint8)
        return torch.stack([self._frame(idx) for idx in indices])


def transcode_video(
    video: str,
    src: Path,
    out: Path,
    *,
    fps: float = FPS,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    crf: int = 14,
    preset: str = "veryfast",
    gop: int = 10,
    threads: int = 4,
    manifest: Path = MANIFEST,
) -> Path:
    """Mode B prep: transcode ``video`` to 10 fps ``width x height`` H.264 ``.mp4``."""
    path, entry = validate_manifest_file(video, src, manifest=manifest)
    final = out / video
    if final.exists():
        raise FileExistsError(final)
    tmp = out / f"{video}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    vf = saccade_ffmpeg_filter(
        int(entry["width"]),
        int(entry["height"]),
        fps=fps,
        target_width=width,
        target_height=height,
    )
    out_mp4 = tmp / MP4_FILE
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-threads",
        str(threads),
        "-i",
        str(path),
        "-an",
        "-sn",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        preset,
        "-g",
        str(gop),
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    with tempfile.TemporaryFile() as err:
        proc = subprocess.run(cmd, stderr=err)
        if proc.returncode != 0:
            err.seek(0)
            msg = err.read().decode(errors="replace").strip()
            raise RuntimeError(f"ffmpeg transcode failed on {path}: {msg}")

    # Count exact decoded frames so TranscodedMP4Source has exact length.
    gen = ffmpeg_frames(
        out_mp4, fps=fps, width=width, height=height, threads=threads, vf="null"
    )
    frame_count = 0
    with closing(gen):
        for _ in gen:
            frame_count += 1
    if frame_count == 0:
        raise RuntimeError(f"transcoded video produced 0 frames: {out_mp4}")

    index = {
        "format": "mp4",
        "file": MP4_FILE,
        "frames": frame_count,
        "shape": [3, height, width],
        "fps": fps,
        "gop": gop,
        "crf": crf,
        "preset": preset,
        "sha256": sha256_file(out_mp4),
        "meta": {
            "video": video,
            "file": entry["file"],
            "url": entry["url"],
            "dataset_license": entry["dataset_license"],
            "upload_license": entry["upload_license"],
            "blur": entry["blur"],
            "source_bytes": entry["bytes"],
            "fps": fps,
            "width": width,
            "height": height,
            "filter": vf,
            "ffmpeg": ffmpeg_version(),
        },
    }
    (tmp / INDEX).write_text(json.dumps(index, indent=1, sort_keys=True))
    os.rename(tmp, final)
    return final


def prepare_video(
    video: str,
    src: Path,
    out: Path,
    *,
    fmt: str = "jpeg_pack",
    fps: float = FPS,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    quality: int = JPEG_QUALITY,
    crf: int = 14,
    preset: str = "veryfast",
    gop: int = 10,
    threads: int = 4,
    manifest: Path = MANIFEST,
) -> Path:
    """Prepare one manifest-validated video into ``out/<video>/``.

    Supports ``fmt="jpeg_pack"`` (Mode C) and ``fmt="mp4"`` (Mode B).
    """
    if fmt == "mp4":
        return transcode_video(
            video,
            src,
            out,
            fps=fps,
            width=width,
            height=height,
            crf=crf,
            preset=preset,
            gop=gop,
            threads=threads,
            manifest=manifest,
        )
    if fmt != "jpeg_pack":
        raise ValueError(f"fmt must be 'jpeg_pack' or 'mp4', not {fmt!r}")

    path, entry = validate_manifest_file(video, src, manifest=manifest)
    final = out / video
    if final.exists():
        raise FileExistsError(final)
    tmp = out / f"{video}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)

    vf = saccade_ffmpeg_filter(
        int(entry["width"]),
        int(entry["height"]),
        fps=fps,
        target_width=width,
        target_height=height,
    )
    meta = {
        "video": video,
        "file": entry["file"],
        "url": entry["url"],
        "dataset_license": entry["dataset_license"],
        "upload_license": entry["upload_license"],
        "blur": entry["blur"],
        "source_bytes": entry["bytes"],
        "fps": fps,
        "width": width,
        "height": height,
        "filter": vf,
        "ffmpeg": ffmpeg_version(),
    }
    frames = ffmpeg_frames(
        path, fps=fps, width=width, height=height, threads=threads, vf=vf
    )
    with (
        closing(frames),
        JpegPackWriter(tmp, (3, height, width), meta, quality=quality) as writer,
    ):
        for frame in frames:
            writer.append(frame)
        if writer.frames == 0:
            raise RuntimeError(f"ffmpeg gave no frames of {path}")
    os.rename(tmp, final)
    return final


def finalize_dataset(
    root: Path,
    *,
    expected: Collection[str] | None = None,
    manifest: Path = MANIFEST,
) -> Path:
    """Write ``root/index.json`` and rename ``root`` to ``saccade-<12 hex>``."""
    if expected is None:
        expected = list_manifest_videos(manifest, status="ok")
    tmps = sorted(d.name for d in root.glob("*.tmp"))
    if tmps:
        raise ValueError(f"unfinished preps under {root}: {', '.join(tmps)}")
    dirs = sorted(d for d in root.iterdir() if d.is_dir() and (d / INDEX).is_file())
    found = {d.name for d in dirs}
    if found != set(expected):
        missing = sorted(set(expected) - found)
        extra = sorted(found - set(expected))
        raise ValueError(
            f"the videos under {root} are not the expected ones: "
            f"missing {missing}, unexpected {extra}"
        )

    entries: dict[str, Any] = {}
    configs: set[tuple[str, float, int, int]] = set()
    for d in dirs:
        raw = (d / INDEX).read_bytes()
        index = json.loads(raw)
        meta = index["meta"]
        if meta.get("video") != d.name:
            raise ValueError(
                f"{d / INDEX} is of video {meta.get('video')!r}, not {d.name!r}"
            )
        fmt = str(index["format"])
        fps = float(meta["fps"])
        width = int(meta["width"])
        height = int(meta["height"])
        configs.add((fmt, fps, width, height))
        entries[d.name] = {
            "format": fmt,
            "frames": int(index["frames"]),
            "index_sha256": hashlib.sha256(raw).hexdigest(),
        }
    if len(configs) != 1:
        raise ValueError(
            f"the videos under {root} differ in (format, fps, width, height): {configs}"
        )
    ((fmt, fps, width, height),) = configs
    top = {
        "format": fmt,
        "fps": fps,
        "width": width,
        "height": height,
        "videos": entries,
    }
    (root / INDEX).write_text(json.dumps(top, indent=1, sort_keys=True))
    target = root.parent / f"{DATASET_PREFIX}{data_version(root / INDEX)}"
    if target == root:
        return root
    if target.exists():
        raise FileExistsError(target)
    os.rename(root, target)
    return target


def list_dataset_videos(root: Path) -> list[str]:
    """Return sorted video names in a finalized dataset at ``root``."""
    return sorted(json.loads((root / INDEX).read_text())["videos"])


def train_videos(
    root_or_manifest: Path = MANIFEST, *, held_out: str = HELD_OUT_DEFAULT
) -> list[str]:
    """Return sorted training video names excluding ``held_out``."""
    if root_or_manifest.is_dir():
        names = list_dataset_videos(root_or_manifest)
    else:
        names = list_manifest_videos(root_or_manifest)
    if held_out not in names:
        raise ValueError(f"{held_out!r} is not in {names}")
    return [name for name in names if name != held_out]


def open_video_source(root: Path, video: str) -> VideoFrameSource:
    """Open ``video`` from a finalized ``jpeg_pack``, ``mp4``, or ``u8`` root."""
    top = json.loads((root / INDEX).read_text())
    if video not in top["videos"]:
        raise ValueError(f"{video!r} not in {root} ({sorted(top['videos'])})")
    fmt = top["videos"][video].get("format", top.get("format"))
    vdir = root / video
    if fmt == "jpeg_pack":
        return JpegPackReader(vdir)
    if fmt == "mp4":
        return TranscodedMP4Source(vdir)
    if fmt == "u8":
        return U8FrameSource(vdir)
    raise ValueError(f"unsupported dataset format {fmt!r} at {root}")


def eval_clip_starts(
    total_frames: int, *, clips: int, length: int, seed: int
) -> Tensor:
    """Deterministic non-overlapping clip start frame indices ``(clips,)`` in time order."""
    if length <= 0 or clips <= 0:
        raise ValueError(f"clips and length must be > 0, got {clips}, {length}")
    slots = total_frames // length
    if clips > slots:
        raise ValueError(
            f"total_frames={total_frames} has {slots} slots of length {length}, "
            f"fewer than clips={clips}"
        )
    gen = torch.Generator().manual_seed(seed)
    return torch.randperm(slots, generator=gen)[:clips].sort().values * length


def extract_eval_clips(
    source: VideoFrameSource, *, clips: int, length: int, seed: int
) -> Tensor:
    """Extract deterministic non-overlapping ``(clips, length, 3, H, W)`` uint8 clips."""
    starts = eval_clip_starts(len(source), clips=clips, length=length, seed=seed)
    rows: list[Tensor] = []
    for s in starts.tolist():
        rows.append(source.read_slice(list(range(s, s + length))))
    return torch.stack(rows)


def cache_eval_clips(
    source: VideoFrameSource,
    cache_dir: Path,
    *,
    video: str = HELD_OUT_DEFAULT,
    clips: int,
    length: int,
    seed: int,
) -> Path:
    """Persist deterministic held-out eval clips losslessly via ``U8Writer``."""
    starts = eval_clip_starts(len(source), clips=clips, length=length, seed=seed)
    data = extract_eval_clips(source, clips=clips, length=length, seed=seed)
    shape = (int(data.shape[2]), int(data.shape[3]), int(data.shape[4]))
    if cache_dir.exists():
        raise FileExistsError(cache_dir)
    tmp = cache_dir.with_name(f"{cache_dir.name}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    meta = {
        "video": video,
        "clips": int(clips),
        "length": int(length),
        "seed": int(seed),
        "starts": starts.tolist(),
    }
    flat = data.reshape(clips * length, *shape)
    with U8Writer(tmp, shape, meta) as writer:
        for i in range(flat.shape[0]):
            writer.append(flat[i])
    os.rename(tmp, cache_dir)
    return cache_dir


def load_eval_clips(cache_dir: Path, *, verify: bool = True) -> Tensor:
    """Load cached eval clips ``(clips, length, 3, H, W)`` uint8, verifying sha256."""
    reader = U8Reader(cache_dir)
    if verify:
        reader.verify()
    meta = reader.index["meta"]
    clips = int(meta["clips"])
    length = int(meta["length"])
    if len(reader) != clips * length:
        raise ValueError(
            f"{cache_dir} has {len(reader)} frames, expected {clips * length}"
        )
    return reader[:].reshape(clips, length, *reader.shape).clone()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="prepare one video into OUT/VIDEO")
    p_prep.add_argument("video")
    p_prep.add_argument("--src", type=Path, default=Path("/datasets/walking_tours"))
    p_prep.add_argument("--out", type=Path, required=True)
    p_prep.add_argument("--format", choices=["jpeg_pack", "mp4"], default="jpeg_pack")
    p_prep.add_argument("--fps", type=float, default=FPS)
    p_prep.add_argument("--width", type=int, default=FRAME_WIDTH)
    p_prep.add_argument("--height", type=int, default=FRAME_HEIGHT)
    p_prep.add_argument("--quality", type=int, default=JPEG_QUALITY)
    p_prep.add_argument("--crf", type=int, default=14)
    p_prep.add_argument("--preset", default="veryfast")
    p_prep.add_argument("--gop", type=int, default=10)
    p_prep.add_argument("--threads", type=int, default=4)

    p_fin = sub.add_parser("finalize", help="write index.json and rename to version")
    p_fin.add_argument("root", type=Path)
    p_fin.add_argument("--expected", nargs="+")

    args = parser.parse_args()
    if args.cmd == "prepare":
        print(
            prepare_video(
                args.video,
                args.src,
                args.out,
                fmt=args.format,
                fps=args.fps,
                width=args.width,
                height=args.height,
                quality=args.quality,
                crf=args.crf,
                preset=args.preset,
                gop=args.gop,
                threads=args.threads,
            )
        )
    else:
        print(finalize_dataset(args.root, expected=args.expected))


if __name__ == "__main__":
    main()
