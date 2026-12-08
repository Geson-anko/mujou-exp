"""Oracle tests for exp.saccade.data and exp.saccade.bench_io."""

import json
import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import pytest
import torch

from exp.lib.rundir import EnvError
from exp.lib.video_io import FRAMES, INDEX, U8Writer
from exp.saccade.bench_io import run_benchmark
from exp.saccade.data import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    JPEG_OFFSETS,
    JPEG_PACK,
    MANIFEST,
    JpegPackReader,
    JpegPackWriter,
    RawMP4Source,
    SyntheticVideoSource,
    TranscodedMP4Source,
    U8FrameSource,
    cache_eval_clips,
    div2k_data_root,
    eval_clip_starts,
    extract_eval_clips,
    finalize_dataset,
    list_manifest_videos,
    load_eval_clips,
    lsdir_data_root,
    open_video_source,
    prepare_video,
    projected_dataset_frames,
    saccade_ffmpeg_filter,
    tours_data_root,
    train_videos,
    validate_manifest_file,
)


def _write_synthetic_mp4(
    path: Path, *, width: int, height: int, fps: str, duration: float
) -> None:
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate={fps}",
        "-t",
        repr(duration),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def _make_mini_manifest(
    path: Path, files: dict[str, tuple[Path, int, int, float]]
) -> None:
    videos = {}
    for name, (mp4, w, h, dur) in files.items():
        videos[name] = {
            "file": mp4.name,
            "url": f"https://example.invalid/{name}",
            "dataset_license": "CC-BY-4.0",
            "upload_license": "unverified",
            "blur": "unverified",
            "status": "ok",
            "bytes": mp4.stat().st_size,
            "duration": dur,
            "width": w,
            "height": h,
            "fps": 30,
            "codec": "h264",
        }
    path.write_text(json.dumps({"videos": videos}, indent=2))


class TestManifestAndPaths:
    def test_manifest_lists_nine_train_and_zurich_held_out(self):
        all_ok = list_manifest_videos(MANIFEST)
        assert len(all_ok) == 10
        assert "Zurich" in all_ok
        assert "Wildlife" in all_ok
        trains = train_videos(MANIFEST, held_out="Zurich")
        assert len(trains) == 9
        assert "Zurich" not in trains
        assert projected_dataset_frames(MANIFEST) > 500_000

    def test_ffmpeg_filter_native_vs_wildlife_bicubic(self):
        assert saccade_ffmpeg_filter(854, 480) == "fps=10"
        assert saccade_ffmpeg_filter(640, 360) == "fps=10,scale=854:480:flags=bicubic"

    def test_tours_data_root_env_and_missing_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("MUJOU_EXP_DATA", str(tmp_path))
        with pytest.raises(EnvError, match="no prepared Walking Tours"):
            tours_data_root("missing-v1")

        ds = tmp_path / "valid-v1"
        ds.mkdir()
        (ds / "index.json").write_text("{}")
        assert tours_data_root("valid-v1") == ds

    def test_div2k_data_root_env_and_missing_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("MUJOU_EXP_DATA", str(tmp_path))
        with pytest.raises(EnvError, match="no prepared DIV2K"):
            div2k_data_root("div2k-720p-missing")

        ds = tmp_path / "div2k-720p-abc123"
        ds.mkdir()
        (ds / "index.json").write_text("{}")
        assert div2k_data_root("div2k-720p-abc123") == ds

    def test_lsdir_data_root_env_and_missing_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("MUJOU_EXP_DATA", str(tmp_path))
        with pytest.raises(EnvError, match="no prepared LSDIR"):
            lsdir_data_root("lsdir-720p-missing")

        ds = tmp_path / "lsdir-720p-abc123"
        ds.mkdir()
        (ds / "index.json").write_text("{}")
        assert lsdir_data_root("lsdir-720p-abc123") == ds

    def test_validate_manifest_file_rejects_bad_size(self, tmp_path: Path):
        mp4 = tmp_path / "Zurich.mp4"
        mp4.write_bytes(b"wrong-size")
        with pytest.raises(ValueError, match="bytes"):
            validate_manifest_file("Zurich", tmp_path, manifest=MANIFEST)


class TestJpegPack:
    def test_roundtrip_frame_exact_seek_and_slice(self, tmp_path: Path):
        src = SyntheticVideoSource(10, height=480, width=854, seed=7)
        frames = [*src.iter_from(0)]
        pack_dir = tmp_path / "pack"

        with JpegPackWriter(
            pack_dir, (3, 480, 854), {"video": "test"}, quality=95
        ) as w:
            for f in frames:
                w.append(f)

        reader = JpegPackReader(pack_dir)
        assert len(reader) == 10
        reader.verify()

        all_decoded = list(reader.iter_from(0))
        assert len(all_decoded) == 10
        for orig, dec in zip(frames, all_decoded, strict=True):
            assert dec.shape == (3, 480, 854)
            assert dec.dtype == torch.uint8
            mae = (orig.float() - dec.float()).abs().mean().item()
            assert mae < 2.0

        # Frame-exact seeking oracle: iter_from(start) == iter_from(0)[start:] bit-for-bit.
        for start in (0, 1, 4, 9, 10):
            tail = list(reader.iter_from(start))
            expected = all_decoded[start:]
            assert len(tail) == len(expected)
            for a, b in zip(tail, expected, strict=True):
                assert torch.equal(a, b)

        # Random access read_slice and indexing.
        picked = reader.read_slice([7, 2, 7, 0])
        assert picked.shape == (4, 3, 480, 854)
        for slot, idx in enumerate((7, 2, 7, 0)):
            assert torch.equal(picked[slot], all_decoded[idx])
        assert torch.equal(reader[-1], all_decoded[-1])

    def test_concurrent_decode_and_free_threaded_gil(self, tmp_path: Path):
        src = SyntheticVideoSource(12, height=480, width=854, seed=3)
        pack_dir = tmp_path / "mt_pack"
        with JpegPackWriter(pack_dir, (3, 480, 854), quality=95) as w:
            for f in src.iter_from(0):
                w.append(f)

        reader = JpegPackReader(pack_dir)
        ref = list(reader.iter_from(0))

        def _worker(tid: int) -> None:
            for i in range(len(reader)):
                idx = (i + tid) % len(reader)
                assert torch.equal(reader[idx], ref[idx])

        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(_worker, range(6)))

        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            is_enabled = getattr(sys, "_is_gil_enabled")
            assert not is_enabled()

    def test_module_imports_do_not_enable_gil_or_import_dynamo(self, tmp_path: Path):
        pack_dir = tmp_path / "subproc_pack"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, torch; "
                    "from pathlib import Path; "
                    "import exp.saccade.data, exp.saccade.stream; "
                    "from exp.lib.provenance import assert_free_threaded; "
                    "from exp.saccade.data import JpegPackReader, JpegPackWriter; "
                    "assert_free_threaded('import'); "
                    f"p = Path({str(pack_dir)!r}); "
                    "w = JpegPackWriter(p, (3, 16, 16), quality=92); "
                    "w.append(torch.zeros((3, 16, 16), dtype=torch.uint8)); "
                    "w.close(); "
                    "r = JpegPackReader(p); "
                    "_ = r[0]; "
                    "assert_free_threaded('jpeg_pack_roundtrip'); "
                    "assert not any(m == 'torchvision' or m.startswith('torchvision.') for m in sys.modules)"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_verify_detects_corruption(self, tmp_path: Path):
        src = SyntheticVideoSource(3, height=64, width=64, seed=1)
        pack_dir = tmp_path / "corrupt"
        with JpegPackWriter(pack_dir, (3, 64, 64)) as w:
            for f in src.iter_from(0):
                w.append(f)

        reader = JpegPackReader(pack_dir)
        reader.verify()

        pack_path = pack_dir / JPEG_PACK
        data = bytearray(pack_path.read_bytes())
        data[0] ^= 0xFF
        pack_path.write_bytes(bytes(data))
        with pytest.raises(ValueError, match="sha256"):
            reader.verify()

        # Truncated offsets should fail on open.
        offsets_path = pack_dir / JPEG_OFFSETS
        offsets_path.write_bytes(offsets_path.read_bytes()[:-4])
        with pytest.raises(ValueError, match="bytes"):
            JpegPackReader(pack_dir)


class TestPrepareAndFinalize:
    @pytest.mark.parametrize("fmt", ["jpeg_pack", "mp4"])
    def test_prepare_and_finalize_mode_b_and_c(self, tmp_path: Path, fmt: str):
        src_dir = tmp_path / "raw"
        src_dir.mkdir()
        w_mp4 = src_dir / "Wildlife.mp4"
        z_mp4 = src_dir / "Zurich.mp4"
        _write_synthetic_mp4(
            w_mp4, width=640, height=360, fps="30000/1001", duration=1.0
        )
        _write_synthetic_mp4(z_mp4, width=854, height=480, fps="30", duration=1.0)
        manifest = tmp_path / "manifest.json"
        _make_mini_manifest(
            manifest,
            {
                "Wildlife": (w_mp4, 640, 360, 1.0),
                "Zurich": (z_mp4, 854, 480, 1.0),
            },
        )

        # Mode A sanity on Wildlife (640x360 -> 854x480) and Zurich.
        raw_w = RawMP4Source.from_manifest("Wildlife", src_dir, manifest=manifest)
        raw_frames = list(raw_w.iter_from(0))
        assert len(raw_frames) >= 8
        assert raw_frames[0].shape == (3, FRAME_HEIGHT, FRAME_WIDTH)
        assert raw_w.read_slice([0, 2]).shape == (2, 3, FRAME_HEIGHT, FRAME_WIDTH)

        prep_root = tmp_path / f"prep_{fmt}"
        prepare_video("Wildlife", src_dir, prep_root, fmt=fmt, manifest=manifest)
        prepare_video("Zurich", src_dir, prep_root, fmt=fmt, manifest=manifest)
        final_root = finalize_dataset(
            prep_root, expected=("Wildlife", "Zurich"), manifest=manifest
        )
        assert final_root.name.startswith("saccade-")
        assert train_videos(final_root, held_out="Zurich") == ["Wildlife"]

        for name in ("Wildlife", "Zurich"):
            reader = open_video_source(final_root, name)
            if fmt == "jpeg_pack":
                assert isinstance(reader, JpegPackReader)
            else:
                assert isinstance(reader, TranscodedMP4Source)
            all_frames = list(reader.iter_from(0))
            assert len(all_frames) == len(reader) >= 8
            assert all_frames[0].shape == (3, FRAME_HEIGHT, FRAME_WIDTH)
            sub = list(reader.iter_from(3))
            assert len(sub) == len(all_frames) - 3
            for a, b in zip(sub, all_frames[3:], strict=True):
                assert torch.equal(a, b)
            sl = reader.read_slice([4, 1])
            assert torch.equal(sl[0], all_frames[4])
            assert torch.equal(sl[1], all_frames[1])

    def test_finalize_rejects_tmp_leftovers(self, tmp_path: Path):
        (tmp_path / "Zurich.tmp").mkdir()
        with pytest.raises(ValueError, match="unfinished"):
            finalize_dataset(tmp_path, expected=("Zurich",))

    def test_transcoded_mp4_sparse_read_slice_matches_iter_from_zero(
        self, tmp_path: Path
    ):
        src_dir = tmp_path / "raw"
        src_dir.mkdir()
        z_mp4 = src_dir / "Zurich.mp4"
        # 16s @ 10fps -> 160 frames, spanning multiple >64-frame clusters and non-GOP offsets.
        _write_synthetic_mp4(z_mp4, width=854, height=480, fps="10", duration=16.0)
        manifest = tmp_path / "manifest.json"
        _make_mini_manifest(manifest, {"Zurich": (z_mp4, 854, 480, 16.0)})

        prep_root = tmp_path / "prep_mp4"
        prepare_video("Zurich", src_dir, prep_root, fmt="mp4", manifest=manifest)
        reader = TranscodedMP4Source(prep_root / "Zurich")
        all_frames = list(reader.iter_from(0))
        assert len(all_frames) >= 158

        sparse_indices = [
            155,
            2,
            73,
            155,
            5,
            148,
            0,
            74,
            159 if len(all_frames) > 159 else 157,
        ]
        sliced = reader.read_slice(sparse_indices)
        assert sliced.shape == (len(sparse_indices), 3, FRAME_HEIGHT, FRAME_WIDTH)
        assert sliced.dtype == torch.uint8
        for slot, idx in enumerate(sparse_indices):
            assert torch.equal(sliced[slot], all_frames[idx])

        empty = reader.read_slice([])
        assert empty.shape == (0, 3, FRAME_HEIGHT, FRAME_WIDTH)


class TestU8FrameSource:
    def test_roundtrip_open_video_source_and_zero_copy_slicing(self, tmp_path: Path):
        src = SyntheticVideoSource(6, height=48, width=64, seed=9)
        frames = [*src.iter_from(0)]
        root = tmp_path / "div2k_u8"
        with U8Writer(root / "train", (3, 48, 64), {"split": "train"}) as w:
            for f in frames:
                w.append(f)
        top = {
            "format": "u8",
            "fps": 1.0,
            "width": 64,
            "height": 48,
            "videos": {"train": {"format": "u8", "frames": 6}},
        }
        (root / INDEX).write_text(json.dumps(top))

        reader = open_video_source(root, "train")
        assert isinstance(reader, U8FrameSource)
        assert len(reader) == 6
        reader.verify()

        for start in (0, 1, 4, 6):
            tail = list(reader.iter_from(start))
            assert len(tail) == 6 - start
            for a, b in zip(tail, frames[start:], strict=True):
                assert torch.equal(a, b)

        contig = reader.read_slice([1, 2, 3])
        assert contig.shape == (3, 3, 48, 64)
        assert torch.equal(contig, torch.stack(frames[1:4]))
        assert (
            contig.untyped_storage().data_ptr()
            == reader[1:4].untyped_storage().data_ptr()
        )

        sparse = reader.read_slice([5, 0, 3, 5])
        for slot, idx in enumerate((5, 0, 3, 5)):
            assert torch.equal(sparse[slot], frames[idx])
        assert reader.read_slice([]).shape == (0, 3, 48, 64)
        assert torch.equal(reader[-1], frames[-1])

        frames_path = root / "train" / FRAMES
        bad = bytearray(frames_path.read_bytes())
        bad[0] ^= 0xFF
        frames_path.write_bytes(bytes(bad))
        with pytest.raises(ValueError, match="sha256"):
            reader.verify()

    def test_open_video_source_dispatches_per_split_format(self, tmp_path: Path):
        src = SyntheticVideoSource(4, height=128, width=192, seed=17)
        frames = [*src.iter_from(0)]
        root = tmp_path / "mixed_root"
        with JpegPackWriter(root / "train", (3, 128, 192), quality=92) as w:
            for f in frames:
                w.append(f)
        with U8Writer(root / "valid", (3, 128, 192)) as w:
            for f in frames:
                w.append(f)
        top = {
            "format": "mixed",
            "fps": 1.0,
            "width": 192,
            "height": 128,
            "videos": {
                "train": {"format": "jpeg_pack", "frames": 4},
                "valid": {"format": "u8", "frames": 4},
            },
        }
        (root / INDEX).write_text(json.dumps(top))

        tr = open_video_source(root, "train")
        va = open_video_source(root, "valid")
        assert isinstance(tr, JpegPackReader)
        assert isinstance(va, U8FrameSource)
        assert torch.equal(va[2], frames[2])
        mae = (tr[2].float() - frames[2].float()).abs().mean().item()
        assert mae < 2.0

    def test_concurrent_u8_reads_keep_gil_disabled(self, tmp_path: Path):
        src = SyntheticVideoSource(12, height=48, width=64, seed=5)
        u8_dir = tmp_path / "mt_u8"
        with U8Writer(u8_dir, (3, 48, 64)) as w:
            for f in src.iter_from(0):
                w.append(f)

        reader = U8FrameSource(u8_dir)
        ref = list(reader.iter_from(0))

        def _worker(tid: int) -> None:
            for i in range(len(reader)):
                idx = (i + tid) % len(reader)
                assert torch.equal(reader[idx], ref[idx])
            sl = reader.read_slice([tid % len(reader), (tid + 3) % len(reader)])
            assert torch.equal(sl[0], ref[tid % len(reader)])
            assert torch.equal(sl[1], ref[(tid + 3) % len(reader)])

        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(_worker, range(6)))

        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            is_enabled = getattr(sys, "_is_gil_enabled")
            assert not is_enabled()


class TestEvalClipsCache:
    def test_eval_clips_deterministic_and_sha_verified(self, tmp_path: Path):
        src = SyntheticVideoSource(40, height=64, width=96, seed=11)
        starts = eval_clip_starts(len(src), clips=3, length=8, seed=99)
        assert starts.shape == (3,)
        assert bool((starts[1:] - starts[:-1] >= 8).all())

        extracted = extract_eval_clips(src, clips=3, length=8, seed=99)
        assert extracted.shape == (3, 8, 3, 64, 96)

        cache_dir = tmp_path / "zurich_eval"
        cache_eval_clips(src, cache_dir, clips=3, length=8, seed=99)
        loaded = load_eval_clips(cache_dir, verify=True)
        assert torch.equal(extracted, loaded)


class TestBenchIOSmoke:
    def test_bench_io_synthetic_modes_abc(self):
        report = run_benchmark(
            modes=("A", "B", "C"), synthetic=True, frames=20, workers=2
        )
        by_mode = {row["mode"]: row for row in report["results"]}
        assert set(by_mode) == {"A", "B", "C"}
        assert by_mode["C"]["frame_exact"] is True
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            assert by_mode["C"]["gil_disabled"] is True
            assert not getattr(sys, "_is_gil_enabled")()
