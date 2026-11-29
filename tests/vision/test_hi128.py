"""Tests of the 128 px data of the VAE -> PA stage (``exp.vision.hi128``): the
check passes data whose every frame is the 64 px frame enlarged and fails a
shift of one frame or another count, and a place reads the stacks of the
same instants (the evaluation's places, the training draws)."""

from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from exp.lib.tours.walking_tours import finalize
from exp.lib.video_io import U8Reader, U8Writer
from exp.vision.compose import to_dict
from exp.vision.hi128 import check, check_places, hires_conf, stacks_at
from exp.vision.iid import Units
from exp.vision.schema import RunConf
from exp.vision.schema.data import DataConf, ToursConf

LO = 16  # the low resolution of the synthetic data; the high one is 2 LO


def write_data(root: Path, frames: dict[str, Tensor]) -> Path:
    """Finalized data of the u8 frames ``(L, 3, s, s)`` of each video."""
    size = next(iter(frames.values())).shape[-1]
    for name, x in sorted(frames.items()):
        with U8Writer(root / name, (3, size, size), {"video": name, "fps": 10.0,
                                                     "size": size}) as w:  # fmt: skip
            for f in x:
                w.append(f)
    return finalize(root, expected=list(frames))


def enlarged(x: Tensor) -> Tensor:
    """Each frame's pixels repeated 2 x 2: its area average is the frame."""
    return x.repeat_interleave(2, -2).repeat_interleave(2, -1)


def lo_frames(lengths: dict[str, int]) -> dict[str, Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        v: torch.randint(256, (n, 3, LO, LO), generator=g, dtype=torch.uint8)
        for v, n in lengths.items()
    }


LENGTHS = {"A": 30, "B": 24, "C": 26, "H": 40}


@pytest.fixture
def lo(tmp_path) -> Path:
    return write_data(tmp_path / "lo", lo_frames(LENGTHS))


class TestCheck:
    def test_the_enlarged_frames_pass(self, tmp_path, lo):
        hi = write_data(tmp_path / "hi", {v: enlarged(x) for v, x in
                                          lo_frames(LENGTHS).items()})  # fmt: skip
        rec = check(lo, hi, count=10)
        assert rec["ok"], rec
        for v, r in rec["videos"].items():
            assert r["checked"] == 10
            assert r["compared"] > 0  # random frames all move
            assert r["d_same"] == 0.0, v

    def test_a_shift_of_one_frame_fails_b(self, tmp_path, lo):
        frames = lo_frames(LENGTHS)
        shifted = {v: enlarged(torch.cat([x[1:], x[-1:]])) for v, x in frames.items()}
        rec = check(lo, write_data(tmp_path / "hi", shifted), count=10)
        assert not rec["ok"]
        assert all(r["a"] and not r["b"] for r in rec["videos"].values())

    def test_another_count_fails_a(self, tmp_path, lo):
        frames = {v: enlarged(x) for v, x in lo_frames(LENGTHS).items()}
        frames["B"] = frames["B"][:-1]
        rec = check(lo, write_data(tmp_path / "hi", frames), count=10)
        assert not rec["ok"]
        assert rec["videos"]["B"]["frames"] == [24, 23]
        assert not rec["videos"]["B"]["a"]

    def test_a_missing_video_fails(self, tmp_path, lo):
        frames = {v: enlarged(x) for v, x in lo_frames(LENGTHS).items() if v != "C"}
        rec = check(lo, write_data(tmp_path / "hi", frames), count=10)
        assert rec["missing"] == ["C"]
        assert not rec["ok"]


def conf_of() -> RunConf:
    return RunConf(name="t", data=DataConf(tours=ToursConf(held_out="H", size=LO)))


class TestPlaces:
    def test_a_place_reads_the_same_instants(self, tmp_path, lo):
        hi = write_data(tmp_path / "hi", {v: enlarged(x) for v, x in
                                          lo_frames(LENGTHS).items()})  # fmt: skip
        places = [("A", 7), ("C", 25), ("A", 12)]
        lo_s = stacks_at(lo, places, 8, 1)
        hi_s = stacks_at(hi, places, 8, 1)
        assert hi_s.shape == (3, 8, 3, 2 * LO, 2 * LO)
        down = F.avg_pool2d(hi_s.flatten(0, 1).double(), 2).unflatten(0, (3, 8))
        assert torch.equal(down, lo_s.double())
        a = U8Reader(lo / "A")
        assert torch.equal(lo_s[0], a[0:8])  # ends at 7: frames 0 .. 7
        assert check_places(hi_s, lo_s) == 0.0
        with pytest.raises(ValueError, match="differ from the places"):
            check_places(stacks_at(hi, [(v, f - 1) for v, f in places], 8, 1), lo_s)

    def test_the_training_draws_are_of_the_same_instants(self, tmp_path, lo):
        hi = write_data(tmp_path / "hi", {v: enlarged(x) for v, x in
                                          lo_frames(LENGTHS).items()})  # fmt: skip
        conf = conf_of()
        hconf = hires_conf(to_dict(conf), hi.name, "cpu")
        assert hconf.data.tours.size == 128 and hconf.data.tours.data_version == hi.name
        x_lo = Units(conf, lo, "all", seed=5).draw(16)
        x_hi = Units(hconf, hi, "all", seed=5).draw(16)
        down = F.avg_pool2d(x_hi.flatten(0, 1).double(), 2).unflatten(0, (16, 8))
        assert torch.equal(down, x_lo.double())
