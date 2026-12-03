"""Tests of the reading's diagnosis (``exp.vision.probe_h``): the dual ridge
is the primal one, the anchors keep their lags inside a video, and a role's
codes and targets are the stacks and the last frames read by hand."""

import torch

from exp.lib.fidelity import pool_obs
from exp.lib.video_io import U8Reader
from exp.vision.fnd_dyn import stack_starts
from exp.vision.probe_h import ProbeConf, _role_data, anchors, ridge_dual
from tests.vision.test_jepa_iid import conf_of, random_tours


def primal(f, y, e, alpha):
    """$(F_c^\\top F_c + \\alpha I)^{-1} F_c^\\top Y_c$ applied to ``e``."""
    f, y, e = f.double(), y.double(), e.double()
    mf, my = f.mean(0), y.mean(0)
    fc = f - mf
    a = torch.linalg.solve(fc.T @ fc + alpha * torch.eye(f.shape[1]), fc.T @ (y - my))
    return (e - mf) @ a + my


class TestRidge:
    def test_the_dual_is_the_primal_narrow_and_wide(self):
        g = torch.Generator().manual_seed(0)
        for d in (5, 40):  # fewer and more coordinates than samples
            f = torch.randn(20, d, generator=g)
            y = torch.randn(20, 3, generator=g)
            e = torch.randn(7, d, generator=g)
            scales = (1e-3, 1.0)
            got = ridge_dual(f, y, [e, f], scales)
            fc = f.double() - f.double().mean(0)
            base = float((fc @ fc.T).trace()) / len(f)
            for i, s in enumerate(scales):
                torch.testing.assert_close(got[i][0], primal(f, y, e, s * base))
                torch.testing.assert_close(got[i][1], primal(f, y, f, s * base))

    def test_a_tiny_ridge_interpolates_the_wide_training_set(self):
        g = torch.Generator().manual_seed(1)
        f, y = torch.randn(10, 50, generator=g), torch.randn(10, 2, generator=g)
        got = ridge_dual(f, y, [f], (1e-9,))[0][0]
        torch.testing.assert_close(got, y.double(), atol=1e-5, rtol=0)


class TestAnchors:
    def test_every_lag_stays_in_its_video_and_none_repeats(self):
        lengths, lag = [5, 2, 9], 3
        got = anchors(lengths, lag, 100, torch.Generator().manual_seed(0))
        assert len(got) == (5 - 3) + 0 + (9 - 3)  # all of them: fewer than asked
        assert all(t + lag < lengths[v] for v, t in got.tolist())
        assert len({tuple(p) for p in got.tolist()}) == len(got)
        some = anchors(lengths, lag, 4, torch.Generator().manual_seed(0))
        assert len(some) == 4 and torch.equal(some, some.unique(dim=0))


class TestRoleData:
    def test_the_codes_and_targets_are_the_stacks_and_last_frames(self, tmp_path):
        root = random_tours(tmp_path / "d")
        conf = conf_of()
        t = conf.data.tours
        span = (t.frames - 1) * t.stride
        pc = ProbeConf(lags=(0, 1, 3), batch=3)
        codes, ys = _role_data(
            lambda x: x.flatten(1).float(), conf, root, ["A", "C"], 6,
            torch.Generator().manual_seed(5), pc, torch.device("cpu"),
        )  # fmt: skip
        readers = [U8Reader(root / v) for v in ("A", "C")]
        starts = [stack_starts(len(r), t.frames, t.stride) for r in readers]
        picks = anchors(
            [len(s) for s in starts], 3, 6, torch.Generator().manual_seed(5)
        )
        assert codes.shape[0] == ys.shape[0] == 6
        for k, (v, i) in enumerate(picks.tolist()):
            r, s = readers[v], starts[v]
            frames = torch.stack([r[int(s[i]) + j * t.stride] for j in range(t.frames)])
            torch.testing.assert_close(codes[k], frames.flatten().float())
            for j, d in enumerate(pc.lags):
                last = r[int(s[i + d]) + span][None]
                torch.testing.assert_close(ys[k, j], pool_obs(last, 32)[0])
