"""I/O benchmark for 480p Walking Tours supply modes (Mode A, Mode B, Mode C).

Benchmarks single-worker and multi-worker (default 6 threads) throughput,
CPU utilization, seek latency, frame-exactness (``iter_from(start) ==
iter_from(0)[start:]``), projected full-dataset storage size, and free-threaded
GIL status (``_is_gil_enabled() == False``).

Run inside ``std-00`` container:
    uv run python -m exp.saccade.bench_io --src /datasets/walking_tours --video Zurich
"""

import argparse
import json
import subprocess
import sys
import sysconfig
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import torch

from exp.lib.provenance import of_diagnosis
from exp.lib.video_io import ffmpeg_frames
from exp.saccade.data import (
    FPS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    JPEG_PACK,
    JPEG_QUALITY,
    MANIFEST,
    MP4_FILE,
    JpegPackReader,
    JpegPackWriter,
    RawMP4Source,
    TranscodedMP4Source,
    VideoFrameSource,
    projected_dataset_frames,
    saccade_ffmpeg_filter,
    validate_manifest_file,
)

__all__ = [
    "MODES",
    "ModeBenchResult",
    "benchmark_source",
    "run_benchmark",
]

MODES: tuple[str, ...] = ("A", "B", "C")
_MAX_DISK_GB = 100.0
_MIN_SINGLE_FPS = 400.0
_MIN_MULTI_FPS = 1500.0


@dataclass(frozen=True)
class ModeBenchResult:
    """Benchmark measurements and acceptance gates for a single I/O mode."""

    mode: str
    description: str
    frames_tested: int
    workers: int
    single_fps: float
    single_cpu_util: float
    multi_fps: float
    multi_cpu_util: float
    bytes_per_frame: float
    projected_dataset_frames: int
    projected_gb: float
    projected_gib: float
    seek_ms: float
    frame_exact: bool
    gil_disabled: bool
    passes_gates: bool


def _is_gil_disabled() -> bool:
    if not sysconfig.get_config_var("Py_GIL_DISABLED"):
        return False
    is_enabled = getattr(sys, "_is_gil_enabled", None)
    return False if is_enabled is None else not bool(is_enabled())


@contextmanager
def _close_iter(it: Any) -> Any:
    try:
        yield it
    finally:
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
            close_fn()


def _consume_frames(source: VideoFrameSource, max_frames: int) -> int:
    count = 0
    with _close_iter(source.iter_from(0)) as it:
        for frame in it:
            if frame.shape != (3, FRAME_HEIGHT, FRAME_WIDTH):
                raise RuntimeError(f"unexpected frame shape: {tuple(frame.shape)}")
            count += 1
            if count >= max_frames:
                break
    return count


def _check_frame_exact(
    source: VideoFrameSource, start_offsets: list[int], max_check: int
) -> tuple[bool, float]:
    baseline: list[torch.Tensor] = []
    with _close_iter(source.iter_from(0)) as it0:
        for idx, frame in enumerate(it0):
            baseline.append(frame)
            if idx + 1 >= max_check:
                break

    exact = True
    seek_times_ms: list[float] = []
    for start in start_offsets:
        if start >= len(baseline):
            continue
        t0 = time.perf_counter()
        seek_frames: list[torch.Tensor] = []
        first_seen = False
        with _close_iter(source.iter_from(start)) as it:
            for frame in it:
                if not first_seen:
                    seek_times_ms.append((time.perf_counter() - t0) * 1000.0)
                    first_seen = True
                seek_frames.append(frame)
                if start + len(seek_frames) >= len(baseline):
                    break
        expected = baseline[start : start + len(seek_frames)]
        if len(seek_frames) != len(expected) or not all(
            torch.equal(a, b) for a, b in zip(seek_frames, expected, strict=True)
        ):
            exact = False
    mean_seek_ms = sum(seek_times_ms) / len(seek_times_ms) if seek_times_ms else 0.0
    return exact, mean_seek_ms


def benchmark_source(
    mode: str,
    description: str,
    make_source: Any,
    *,
    frames: int,
    workers: int,
    bytes_per_frame: float,
    full_dataset_frames: int,
) -> ModeBenchResult:
    """Measure single-worker, multi-worker, seek, exactness, and GIL for a source."""
    src0 = make_source()
    n_avail = min(frames, len(src0))
    if n_avail < 2:
        raise ValueError(f"need at least 2 frames to benchmark, got {n_avail}")

    # Warm up one pass before timing.
    _consume_frames(src0, min(16, n_avail))

    # Single worker throughput.
    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    n1 = _consume_frames(make_source(), n_avail)
    wall1 = time.perf_counter() - wall0
    cpu1 = time.process_time() - cpu0
    single_fps = n1 / max(wall1, 1e-9)
    single_cpu_util = cpu1 / max(wall1, 1e-9)

    # Multi-worker concurrent throughput.
    def _worker(_: int) -> int:
        return _consume_frames(make_source(), n_avail)

    wall0 = time.perf_counter()
    cpu0 = time.process_time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        counts = list(ex.map(_worker, range(workers)))
    wall_m = time.perf_counter() - wall0
    cpu_m = time.process_time() - cpu0
    multi_fps = sum(counts) / max(wall_m, 1e-9)
    multi_cpu_util = cpu_m / max(wall_m, 1e-9)

    # Frame-exactness & seek latency across representative offsets.
    check_cap = min(n_avail, 60)
    offsets = sorted({1, min(7, check_cap - 1), min(13, check_cap - 1), check_cap // 2})
    offsets = [o for o in offsets if 0 < o < check_cap]
    frame_exact, seek_ms = _check_frame_exact(make_source(), offsets, check_cap)

    gil_disabled = _is_gil_disabled()
    free_threaded_ok = (not sysconfig.get_config_var("Py_GIL_DISABLED")) or gil_disabled

    projected_bytes = bytes_per_frame * full_dataset_frames
    projected_gb = projected_bytes / 1e9
    projected_gib = projected_bytes / (2**30)
    passes = (
        projected_gb <= _MAX_DISK_GB
        and frame_exact
        and single_fps >= _MIN_SINGLE_FPS
        and multi_fps >= _MIN_MULTI_FPS
        and free_threaded_ok
    )
    return ModeBenchResult(
        mode=mode,
        description=description,
        frames_tested=n_avail,
        workers=workers,
        single_fps=round(single_fps, 2),
        single_cpu_util=round(single_cpu_util, 3),
        multi_fps=round(multi_fps, 2),
        multi_cpu_util=round(multi_cpu_util, 3),
        bytes_per_frame=round(bytes_per_frame, 1),
        projected_dataset_frames=full_dataset_frames,
        projected_gb=round(projected_gb, 2),
        projected_gib=round(projected_gib, 2),
        seek_ms=round(seek_ms, 3),
        frame_exact=frame_exact,
        gil_disabled=gil_disabled,
        passes_gates=passes,
    )


def _create_synthetic_mp4(path: Path, *, duration_sec: float) -> None:
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={FRAME_WIDTH}x{FRAME_HEIGHT}:rate=30",
        "-t",
        repr(duration_sec),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def _prepare_clip_mode_b(
    raw_mp4: Path,
    out_dir: Path,
    *,
    src_width: int,
    src_height: int,
    duration_sec: float,
    threads: int,
) -> tuple[Path, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / MP4_FILE
    vf = saccade_ffmpeg_filter(src_width, src_height, fps=FPS)
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-threads",
        str(threads),
        "-t",
        repr(duration_sec),
        "-i",
        str(raw_mp4),
        "-an",
        "-sn",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-preset",
        "veryfast",
        "-g",
        "10",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    count = 0
    gen = ffmpeg_frames(
        out_mp4,
        fps=FPS,
        width=FRAME_WIDTH,
        height=FRAME_HEIGHT,
        threads=threads,
        vf="null",
    )
    with closing(gen):
        for _ in gen:
            count += 1
    return out_mp4, count


def _prepare_clip_mode_c(
    raw_mp4: Path,
    out_dir: Path,
    *,
    src_width: int,
    src_height: int,
    max_frames: int,
    quality: int,
    threads: int,
) -> Path:
    vf = saccade_ffmpeg_filter(src_width, src_height, fps=FPS)
    gen = ffmpeg_frames(
        raw_mp4,
        fps=FPS,
        width=FRAME_WIDTH,
        height=FRAME_HEIGHT,
        duration=max_frames / FPS + 1.0,
        threads=threads,
        vf=vf,
    )
    with (
        closing(gen),
        JpegPackWriter(out_dir, (3, FRAME_HEIGHT, FRAME_WIDTH), quality=quality) as w,
    ):
        for frame in gen:
            w.append(frame)
            if w.frames >= max_frames:
                break
    return out_dir


def run_benchmark(
    *,
    modes: tuple[str, ...] = MODES,
    src_dir: Path = Path("/datasets/walking_tours"),
    video: str = "Zurich",
    frames: int = 200,
    workers: int = 6,
    ffmpeg_threads: int = 4,
    jpeg_quality: int = JPEG_QUALITY,
    synthetic: bool = False,
    mode_b_dir: Path | None = None,
    mode_c_dir: Path | None = None,
) -> dict[str, Any]:
    """Run requested I/O benchmarks and return a structured JSON-serializable report."""
    for m in modes:
        if m not in MODES:
            raise ValueError(f"unknown mode {m!r}; expected subset of {MODES}")

    full_frames = projected_dataset_frames(MANIFEST, fps=FPS)
    results: list[ModeBenchResult] = []

    with tempfile.TemporaryDirectory(prefix="saccade_bench_") as tmp_str:
        tmp = Path(tmp_str)
        if synthetic:
            raw_mp4 = tmp / "synthetic.mp4"
            _create_synthetic_mp4(raw_mp4, duration_sec=frames / FPS + 0.5)
            src_w, src_h = FRAME_WIDTH, FRAME_HEIGHT
            raw_count = frames
        else:
            raw_mp4, entry = validate_manifest_file(video, src_dir, manifest=MANIFEST)
            src_w, src_h = int(entry["width"]), int(entry["height"])
            raw_count = round(float(entry["duration"]) * FPS)

        if "A" in modes:
            results.append(
                benchmark_source(
                    "A",
                    "On-the-fly raw .mp4 ffmpeg pipe (fps=10, bicubic if 640x360)",
                    lambda: RawMP4Source(
                        raw_mp4,
                        num_frames=raw_count,
                        fps=FPS,
                        width=FRAME_WIDTH,
                        height=FRAME_HEIGHT,
                        src_width=src_w,
                        src_height=src_h,
                        threads=ffmpeg_threads,
                    ),
                    frames=frames,
                    workers=workers,
                    bytes_per_frame=0.0,
                    full_dataset_frames=full_frames,
                )
            )

        if "B" in modes:
            if mode_b_dir is not None:
                b_src = TranscodedMP4Source(mode_b_dir, threads=ffmpeg_threads)
                b_bytes = (mode_b_dir / MP4_FILE).stat().st_size / len(b_src)
                make_b = lambda: TranscodedMP4Source(  # noqa: E731
                    mode_b_dir, threads=ffmpeg_threads
                )
            else:
                b_dir = tmp / "mode_b"
                b_mp4, b_count = _prepare_clip_mode_b(
                    raw_mp4,
                    b_dir,
                    src_width=src_w,
                    src_height=src_h,
                    duration_sec=frames / FPS + 0.2,
                    threads=ffmpeg_threads,
                )
                b_bytes = b_mp4.stat().st_size / max(b_count, 1)
                make_b = lambda: TranscodedMP4Source(  # noqa: E731
                    b_mp4,
                    num_frames=b_count,
                    fps=FPS,
                    width=FRAME_WIDTH,
                    height=FRAME_HEIGHT,
                    gop=10,
                    threads=ffmpeg_threads,
                )
            results.append(
                benchmark_source(
                    "B",
                    "Pre-transcoded 10fps 854x480 H.264 (libx264 crf=14 g=10)",
                    make_b,
                    frames=frames,
                    workers=workers,
                    bytes_per_frame=b_bytes,
                    full_dataset_frames=full_frames,
                )
            )

        if "C" in modes:
            c_dir = (
                mode_c_dir
                if mode_c_dir is not None
                else _prepare_clip_mode_c(
                    raw_mp4,
                    tmp / "mode_c",
                    src_width=src_w,
                    src_height=src_h,
                    max_frames=frames,
                    quality=jpeg_quality,
                    threads=ffmpeg_threads,
                )
            )
            c_reader = JpegPackReader(c_dir)
            c_bytes = (c_dir / JPEG_PACK).stat().st_size / max(len(c_reader), 1)
            results.append(
                benchmark_source(
                    "C",
                    f"JpegPack (q={jpeg_quality}) + torchvision.io.decode_jpeg",
                    lambda: JpegPackReader(c_dir),
                    frames=frames,
                    workers=workers,
                    bytes_per_frame=c_bytes,
                    full_dataset_frames=full_frames,
                )
            )

    prov = of_diagnosis(
        {
            "modes": list(modes),
            "video": "synthetic" if synthetic else video,
            "frames": frames,
            "workers": workers,
            "jpeg_quality": jpeg_quality,
        }
    )
    return {
        "provenance": prov,
        "gates": {
            "max_disk_gb": _MAX_DISK_GB,
            "min_single_fps": _MIN_SINGLE_FPS,
            "min_multi_fps": _MIN_MULTI_FPS,
            "require_frame_exact": True,
            "require_gil_disabled": True,
        },
        "results": [asdict(r) for r in results],
    }


def _print_table(report: dict[str, Any]) -> None:
    print(
        f"{'Mode':<4} {'1-W fps':>9} {'6-W fps':>9} {'Seek ms':>8} "
        f"{'Exact':>6} {'Proj GB':>8} {'GIL=off':>8} {'Pass':>6}"
    )
    print("-" * 68)
    for row in report["results"]:
        print(
            f"{row['mode']:<4} "
            f"{row['single_fps']:9.1f} "
            f"{row['multi_fps']:9.1f} "
            f"{row['seek_ms']:8.2f} "
            f"{str(row['frame_exact']):>6} "
            f"{row['projected_gb']:8.2f} "
            f"{str(row['gil_disabled']):>8} "
            f"{str(row['passes_gates']):>6}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    parser.add_argument("--src", type=Path, default=Path("/datasets/walking_tours"))
    parser.add_argument("--video", default="Zurich")
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ffmpeg-threads", type=int, default=4)
    parser.add_argument("--jpeg-quality", type=int, default=JPEG_QUALITY)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--mode-b-dir", type=Path)
    parser.add_argument("--mode-c-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    report = run_benchmark(
        modes=tuple(args.modes),
        src_dir=args.src,
        video=args.video,
        frames=args.frames,
        workers=args.workers,
        ffmpeg_threads=args.ffmpeg_threads,
        jpeg_quality=args.jpeg_quality,
        synthetic=args.synthetic,
        mode_b_dir=args.mode_b_dir,
        mode_c_dir=args.mode_c_dir,
    )
    _print_table(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
