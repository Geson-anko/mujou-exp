"""Oracle tests for exp.saccade.prep_lsdir."""

import ast
import json
import struct
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from exp.saccade.data import (
    JpegPackReader,
    U8FrameSource,
    lsdir_data_root,
    open_video_source,
)
from exp.saccade.prep_lsdir import (
    INDEX,
    JPEG_OFFSETS,
    JPEG_PACK,
    crop_and_resize_rgb,
    prepare_lsdir,
    verify_lsdir_dataset,
)


def _save_gradient_png(path: Path, width: int, height: int, *, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.linspace(0.0, 255.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 255.0, width, dtype=np.float32)[None, :]
    r = ((x * 0.7 + (seed * 37) % 100) % 256).astype(np.uint8)
    g = ((y * 0.7 + (seed * 53) % 100) % 256).astype(np.uint8)
    b = (((x + y) * 0.35 + (seed * 71) % 100) % 256).astype(np.uint8)
    rgb = np.stack(
        [
            np.broadcast_to(r, (height, width)),
            np.broadcast_to(g, (height, width)),
            np.broadcast_to(b, (height, width)),
        ],
        axis=-1,
    )
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")


class TestCropAndResize:
    @pytest.mark.parametrize(
        ("src_w", "src_h", "dst_w", "dst_h", "rgb"),
        [
            (2040, 1356, 1280, 720, (210, 80, 40)),  # landscape 3:2 -> 16:9
            (256, 72, 128, 72, (30, 140, 220)),  # wide panoramic -> 16:9
            (1356, 2040, 1280, 720, (45, 190, 95)),  # portrait 2:3 -> 16:9
            (540, 540, 1280, 720, (175, 65, 195)),  # small square <720p -> 16:9
        ],
    )
    def test_landscape_wide_portrait_and_small_images_have_zero_black_bars(
        self, src_w: int, src_h: int, dst_w: int, dst_h: int, rgb: tuple[int, int, int]
    ):
        im = Image.new("RGB", (src_w, src_h), color=rgb)
        out = crop_and_resize_rgb(im, width=dst_w, height=dst_h)
        assert out.shape == (dst_h, dst_w, 3)
        assert out.dtype == np.uint8
        expected = np.array(rgb, dtype=np.uint8)
        assert np.all(out == expected)

    def test_upright_orientation_and_centered_crop_geometry(self):
        # Portrait 100x200 -> target 100x50: scale = 1.0, crops top 75 and bottom 75 rows,
        # keeping middle 50 rows while preserving top-above-bottom upright order.
        arr = np.zeros((200, 100, 3), dtype=np.uint8)
        arr[:100, :, :] = np.array([220, 40, 30], dtype=np.uint8)  # top half red
        arr[100:, :, :] = np.array([30, 60, 230], dtype=np.uint8)  # bottom half blue
        out = crop_and_resize_rgb(
            Image.fromarray(arr, mode="RGB"), width=100, height=50
        )
        assert out.shape == (50, 100, 3)
        assert np.all(out[:25, :, :] == np.array([220, 40, 30], dtype=np.uint8))
        assert np.all(out[25:, :, :] == np.array([30, 60, 230], dtype=np.uint8))

        # Wide 200x50 -> target 100x50: crops left 50 and right 50 cols.
        wide = np.zeros((50, 200, 3), dtype=np.uint8)
        wide[:, :100, :] = np.array([20, 200, 80], dtype=np.uint8)
        wide[:, 100:, :] = np.array([200, 180, 20], dtype=np.uint8)
        out_w = crop_and_resize_rgb(
            Image.fromarray(wide, mode="RGB"), width=100, height=50
        )
        assert np.all(out_w[:, :50, :] == np.array([20, 200, 80], dtype=np.uint8))
        assert np.all(out_w[:, 50:, :] == np.array([200, 180, 20], dtype=np.uint8))


class TestPrepareAndVerifyLsdir:
    def _build_synthetic_sources(self, base: Path) -> tuple[Path, Path]:
        lsdir_src = base / "lsdir" / "train" / "HR"
        div2k_src = base / "div2k"
        # Nested LSDIR directories, out-of-order creation to test deterministic sorting.
        _save_gradient_png(lsdir_src / "0002000" / "0001001.png", 96, 64, seed=1)
        _save_gradient_png(lsdir_src / "0001000" / "0000002.png", 64, 96, seed=2)
        _save_gradient_png(lsdir_src / "0001000" / "0000001.png", 48, 48, seed=3)

        _save_gradient_png(div2k_src / "DIV2K_train_HR" / "0002.png", 120, 60, seed=4)
        _save_gradient_png(div2k_src / "DIV2K_train_HR" / "0001.png", 80, 100, seed=5)

        _save_gradient_png(div2k_src / "DIV2K_valid_HR" / "0802.png", 100, 80, seed=6)
        _save_gradient_png(div2k_src / "DIV2K_valid_HR" / "0801.png", 72, 128, seed=7)
        return lsdir_src, div2k_src

    def test_prepare_lsdir_roundtrip_workers_and_deterministic_hash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        had_torchvision = any(
            m == "torchvision" or m.startswith("torchvision.") for m in sys.modules
        )
        lsdir_a, div2k_a = self._build_synthetic_sources(tmp_path / "src_a")
        lsdir_b, div2k_b = self._build_synthetic_sources(tmp_path / "src_b")

        out_a = prepare_lsdir(
            lsdir_a,
            div2k_a,
            tmp_path / "out_a",
            width=64,
            height=36,
            quality=92,
            workers=1,
        )
        out_b = prepare_lsdir(
            lsdir_b,
            div2k_b,
            tmp_path / "out_b",
            width=64,
            height=36,
            quality=92,
            workers=2,
        )

        assert out_a.name == out_b.name
        assert out_a.name.startswith("lsdir-36p-")
        assert len(out_a.name.removeprefix("lsdir-36p-")) == 12
        assert (out_a.stat().st_mode & 0o777) == 0o755
        assert (out_a / INDEX).read_bytes() == (out_b / INDEX).read_bytes()
        assert (out_a / "train" / JPEG_PACK).read_bytes() == (
            out_b / "train" / JPEG_PACK
        ).read_bytes()
        assert (out_a / "train" / JPEG_OFFSETS).read_bytes() == (
            out_b / "train" / JPEG_OFFSETS
        ).read_bytes()

        top = json.loads((out_a / INDEX).read_text())
        assert top["width"] == 64
        assert top["height"] == 36
        assert top["quality"] == 92
        assert set(top["videos"]) == {"train", "div2k_train", "valid"}
        assert top["videos"]["train"]["format"] == "jpeg_pack"
        assert top["videos"]["div2k_train"]["format"] == "jpeg_pack"
        assert top["videos"]["valid"]["format"] == "u8"

        monkeypatch.setenv("MUJOU_EXP_DATA", str(tmp_path / "out_a"))
        assert lsdir_data_root(out_a.name) == out_a

        tr_src = open_video_source(out_a, "train")
        d2k_src = open_video_source(out_a, "div2k_train")
        va_src = open_video_source(out_a, "valid")
        assert isinstance(tr_src, JpegPackReader)
        assert isinstance(d2k_src, JpegPackReader)
        assert isinstance(va_src, U8FrameSource)
        assert len(tr_src) == 3
        assert len(d2k_src) == 2
        assert len(va_src) == 2
        tr_src.verify()
        d2k_src.verify()
        va_src.verify()

        # Verify offsets.i64 layout matches JpegPackReader expectations.
        raw_offsets = (out_a / "train" / JPEG_OFFSETS).read_bytes()
        offsets = struct.unpack(f"<{len(tr_src) + 1}q", raw_offsets)
        assert offsets[0] == 0
        assert offsets[-1] == (out_a / "train" / JPEG_PACK).stat().st_size

        # Verify sorted relative path order and pixel agreement.
        assert tr_src.index["meta"]["files"] == [
            "0001000/0000001.png",
            "0001000/0000002.png",
            "0002000/0001001.png",
        ]
        for idx, rel in enumerate(tr_src.index["meta"]["files"]):
            with Image.open(lsdir_a / rel) as im:
                expected = torch.from_numpy(
                    np.ascontiguousarray(
                        crop_and_resize_rgb(im, 64, 36).transpose(2, 0, 1)
                    )
                )
            mae = (tr_src[idx].float() - expected.float()).abs().mean().item()
            assert mae < 2.5

        for idx, rel in enumerate(["0801.png", "0802.png"]):
            with Image.open(div2k_a / "DIV2K_valid_HR" / rel) as im:
                expected = torch.from_numpy(
                    np.ascontiguousarray(
                        crop_and_resize_rgb(im, 64, 36).transpose(2, 0, 1)
                    )
                )
            assert torch.equal(va_src[idx], expected)

        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            assert not getattr(sys, "_is_gil_enabled")()
        if not had_torchvision:
            assert not any(
                m == "torchvision" or m.startswith("torchvision.") for m in sys.modules
            )
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import exp.saccade.prep_lsdir, exp.saccade.data; "
                "assert not any(m == 'torchvision' or m.startswith('torchvision.') for m in sys.modules)",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr

    def test_limit_caps_each_split_deterministically(self, tmp_path: Path):
        lsdir_src, div2k_src = self._build_synthetic_sources(tmp_path / "src")
        out = prepare_lsdir(
            lsdir_src,
            div2k_src,
            tmp_path / "out",
            width=64,
            height=36,
            limit=2,
        )
        tr_src = open_video_source(out, "train")
        assert isinstance(tr_src, JpegPackReader)
        assert len(tr_src) == 2
        assert tr_src.index["meta"]["files"] == [
            "0001000/0000001.png",
            "0001000/0000002.png",
        ]

    def test_verify_detects_corruption(self, tmp_path: Path):
        lsdir_src, div2k_src = self._build_synthetic_sources(tmp_path / "src")
        out = prepare_lsdir(lsdir_src, div2k_src, tmp_path / "out", width=32, height=18)

        # Corrupt u8 frames
        valid_frames = out / "valid" / "frames.u8"
        orig_u8 = valid_frames.read_bytes()
        bad_u8 = bytearray(orig_u8)
        bad_u8[0] ^= 0xFF
        valid_frames.write_bytes(bytes(bad_u8))
        with pytest.raises(ValueError, match="sha256"):
            verify_lsdir_dataset(out)
        valid_frames.write_bytes(orig_u8)

        # Corrupt jpack bytes
        jpack = out / "train" / JPEG_PACK
        bad_jp = bytearray(jpack.read_bytes())
        bad_jp[0] ^= 0xFF
        jpack.write_bytes(bytes(bad_jp))
        with pytest.raises(ValueError, match="sha256"):
            verify_lsdir_dataset(out)

    def test_prep_lsdir_has_no_torch_or_exp_imports_and_runs_standalone(
        self, tmp_path: Path
    ):
        prep_path = (
            Path(__file__).resolve().parents[2] / "exp" / "saccade" / "prep_lsdir.py"
        )
        tree = ast.parse(prep_path.read_text())
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.add(node.module)
        assert not any(
            name == "torch"
            or name.startswith("torch.")
            or name == "torchvision"
            or name.startswith("torchvision.")
            or name.startswith("exp.")
            for name in imported
        )

        lsdir_src, div2k_src = self._build_synthetic_sources(tmp_path / "src")
        out_dir = tmp_path / "out"
        proc = subprocess.run(
            [
                sys.executable,
                str(prep_path),
                "--lsdir-src",
                str(lsdir_src),
                "--div2k-src",
                str(div2k_src),
                "--out-dir",
                str(out_dir),
                "--width",
                "32",
                "--height",
                "18",
                "--quality",
                "92",
                "--workers",
                "2",
                "--limit",
                "2",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        created = Path(proc.stdout.strip())
        assert created.is_dir()
        assert verify_lsdir_dataset(created) == created.name.rsplit("-", 1)[1]

        ver_proc = subprocess.run(
            [
                sys.executable,
                str(prep_path),
                "--verify-only",
                str(created),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ver_proc.returncode == 0, ver_proc.stderr
        assert "verified" in ver_proc.stdout
