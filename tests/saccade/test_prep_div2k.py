"""Oracle tests for exp.saccade.prep_div2k."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from exp.saccade.data import U8FrameSource, open_video_source, train_videos
from exp.saccade.prep_div2k import (
    INDEX,
    prepare_div2k,
    resize_and_pad_rgb,
    verify_div2k_dataset,
)


def _save_solid_png(
    path: Path, width: int, height: int, rgb: tuple[int, int, int]
) -> None:
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = rgb[0]
    arr[:, :, 1] = rgb[1]
    arr[:, :, 2] = rgb[2]
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


class TestResizeAndPad:
    def test_landscape_vertical_and_horizontal_centered_zero_padding(self):
        # 2040x1356 -> 1280x720: scale = 720 / 1356 -> new_w = 1083, new_h = 720, pad_x = 98
        landscape = Image.new("RGB", (2040, 1356), color=(210, 80, 40))
        out_l = resize_and_pad_rgb(landscape, width=1280, height=720)
        assert out_l.shape == (720, 1280, 3)
        assert out_l.dtype == np.uint8
        assert np.all(out_l[:, :98, :] == 0)
        assert np.all(out_l[:, 98 + 1083 :, :] == 0)
        assert np.all(
            out_l[:, 98 : 98 + 1083, :] == np.array([210, 80, 40], dtype=np.uint8)
        )

        # Wide panoramic 256x72 -> 128x72: scale = 0.5 -> new_w = 128, new_h = 36, pad_y = 18
        wide = Image.new("RGB", (256, 72), color=(30, 140, 220))
        out_w = resize_and_pad_rgb(wide, width=128, height=72)
        assert out_w.shape == (72, 128, 3)
        assert np.all(out_w[:18, :, :] == 0)
        assert np.all(out_w[18 + 36 :, :, :] == 0)
        assert np.all(
            out_w[18 : 18 + 36, :, :] == np.array([30, 140, 220], dtype=np.uint8)
        )

    def test_portrait_centered_zero_padding(self):
        # 1356x2040 -> 1280x720: scale = 720 / 2040 -> new_w = 479, new_h = 720, pad_x = 400
        portrait = Image.new("RGB", (1356, 2040), color=(45, 190, 95))
        out = resize_and_pad_rgb(portrait, width=1280, height=720)
        assert out.shape == (720, 1280, 3)
        assert out.dtype == np.uint8
        assert np.all(out[:, :400, :] == 0)
        assert np.all(out[:, 400 + 479 :, :] == 0)
        assert np.all(
            out[:, 400 : 400 + 479, :] == np.array([45, 190, 95], dtype=np.uint8)
        )


class TestPrepareAndVerifyDiv2k:
    def test_prepare_div2k_roundtrip_with_u8_frame_source_and_deterministic_hash(
        self, tmp_path: Path
    ):
        for tag in ("run_a", "run_b"):
            src = tmp_path / tag / "src"
            (src / "DIV2K_train_HR").mkdir(parents=True)
            (src / "DIV2K_valid_HR").mkdir(parents=True)
            _save_solid_png(src / "DIV2K_train_HR" / "0001.png", 96, 64, (200, 10, 20))
            _save_solid_png(src / "DIV2K_train_HR" / "0002.png", 64, 96, (10, 210, 30))
            _save_solid_png(src / "DIV2K_valid_HR" / "0801.png", 128, 48, (40, 50, 220))

        out_a = prepare_div2k(
            tmp_path / "run_a" / "src",
            tmp_path / "run_a" / "out",
            width=64,
            height=36,
        )
        out_b = prepare_div2k(
            tmp_path / "run_b" / "src",
            tmp_path / "run_b" / "out",
            width=64,
            height=36,
        )

        assert out_a.name == out_b.name
        assert out_a.name.startswith("div2k-36p-")
        assert len(out_a.name.removeprefix("div2k-36p-")) == 12
        assert (out_a / INDEX).read_bytes() == (out_b / INDEX).read_bytes()

        top = json.loads((out_a / INDEX).read_text())
        assert top["format"] == "u8"
        assert top["fps"] == 1.0
        assert top["width"] == 64
        assert top["height"] == 36
        assert set(top["videos"]) == {"train", "valid"}
        assert train_videos(out_a, held_out="valid") == ["train"]

        tr_src = open_video_source(out_a, "train")
        va_src = open_video_source(out_a, "valid")
        assert isinstance(tr_src, U8FrameSource)
        assert isinstance(va_src, U8FrameSource)
        assert len(tr_src) == 2
        assert len(va_src) == 1
        tr_src.verify()
        va_src.verify()

        with Image.open(
            tmp_path / "run_a" / "src" / "DIV2K_train_HR" / "0001.png"
        ) as im0:
            exp0 = torch.from_numpy(resize_and_pad_rgb(im0, 64, 36).transpose(2, 0, 1))
        with Image.open(
            tmp_path / "run_a" / "src" / "DIV2K_train_HR" / "0002.png"
        ) as im1:
            exp1 = torch.from_numpy(resize_and_pad_rgb(im1, 64, 36).transpose(2, 0, 1))
        assert torch.equal(tr_src[0], exp0)
        assert torch.equal(tr_src[1], exp1)

    def test_verify_detects_corruption(self, tmp_path: Path):
        src = tmp_path / "src"
        (src / "DIV2K_train_HR").mkdir(parents=True)
        (src / "DIV2K_valid_HR").mkdir(parents=True)
        _save_solid_png(src / "DIV2K_train_HR" / "0001.png", 64, 48, (120, 60, 30))
        _save_solid_png(src / "DIV2K_valid_HR" / "0801.png", 48, 64, (30, 90, 150))

        final_dir = prepare_div2k(src, tmp_path / "out", width=32, height=24)
        frames_path = final_dir / "train" / "frames.u8"
        raw = bytearray(frames_path.read_bytes())
        raw[0] ^= 0xFF
        frames_path.write_bytes(bytes(raw))

        with pytest.raises(ValueError, match="sha256"):
            verify_div2k_dataset(final_dir)

    def test_prep_div2k_has_no_torch_or_video_io_imports_and_runs_standalone(
        self, tmp_path: Path
    ):
        prep_path = (
            Path(__file__).resolve().parents[2] / "exp" / "saccade" / "prep_div2k.py"
        )
        tree = ast.parse(prep_path.read_text())
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.add(node.module)
        assert not any(
            name == "torch" or name.startswith("torch.") or name.startswith("exp.")
            for name in imported
        )

        src = tmp_path / "src"
        (src / "DIV2K_train_HR").mkdir(parents=True)
        (src / "DIV2K_valid_HR").mkdir(parents=True)
        _save_solid_png(src / "DIV2K_train_HR" / "0001.png", 40, 30, (1, 2, 3))
        _save_solid_png(src / "DIV2K_valid_HR" / "0801.png", 30, 40, (4, 5, 6))
        out_dir = tmp_path / "out"

        proc = subprocess.run(
            [
                sys.executable,
                str(prep_path),
                "--src",
                str(src),
                "--out-dir",
                str(out_dir),
                "--width",
                "32",
                "--height",
                "18",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        created = Path(proc.stdout.strip())
        assert created.is_dir()
        assert verify_div2k_dataset(created) == created.name.rsplit("-", 1)[1]
