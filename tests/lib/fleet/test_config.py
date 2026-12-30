import tomllib
from pathlib import Path

import pytest

from exp.lib.fleet.config import FleetConf, Gpu
from tests.lib.fleet.fleetkit import REPO


def _toml(more: str = "") -> dict:
    return tomllib.loads(
        'nas = "/n"\nroot = "/r"\ncheckout = "/c"\ncontainer = "c"\nuser = "u"\n'
        'head = "a"\nhosts = ["a", "b"]\n\n'
        "[slots]\ncpu = 14\nsmt = true\nram_gb = 52\n"
        'gpus = [{index = 0, model = "4090", mem_gb = 22.0, jobs = 6}]\n' + more
    )


class TestConfig:
    def test_the_fleet_toml_of_the_repo(self):
        conf = FleetConf.load(REPO / "fleet.toml")
        assert conf.head == "exp-3070-full"
        assert conf.head in conf.hosts
        assert conf.hosts == ("exp-3070-full", "exp-5070ti")
        assert set(conf.slots) == set(conf.hosts)
        s3070 = conf.slots["exp-3070-full"]
        assert (s3070.cpu, s3070.smt, s3070.ram_gb) == (56, False, 42.0)
        assert s3070.models == ("3070",) * 8
        assert [g.index for g in s3070.gpus] == list(range(8))
        assert all(g.mem_gb == 7.0 and g.jobs == 2 for g in s3070.gpus)
        assert conf.fast_dir("exp-3070-full") == Path("/fast/fleet")
        assert conf.hdd_dir("exp-3070-full") == Path("/hdd/fleet")
        assert conf.runs_dir("exp-3070-full") == Path("/fast/fleet/runs")
        assert conf.data_dir("exp-3070-full") == Path("/fast/fleet/data")
        assert conf.cargo_target_dir("exp-3070-full") == Path(
            "/fast/fleet/cargo-target"
        )
        s5070 = conf.slots["exp-5070ti"]
        assert (s5070.cpu, s5070.smt, s5070.ram_gb) == (14, False, 38.0)
        assert s5070.gpus == (Gpu(index=0, model="5070ti", mem_gb=13.9, jobs=4),)
        assert conf.fast_dir("exp-5070ti") is None
        assert conf.hdd_dir("exp-5070ti") is None
        assert conf.runs_dir("exp-5070ti") == conf.root / "runs"
        assert conf.data_dir("exp-5070ti") == Path("/nas/geson/mujou-exp/data")
        assert conf.cargo_target_dir("exp-5070ti") == conf.root / "cargo-target"
        assert conf.models == ("3070", "5070ti")

    def test_a_host_table_replaces_only_its_keys(self):
        conf = FleetConf.from_dict(_toml("[slots.b]\ncpu = 6\ngpus = []\n"))
        a, b = conf.slots["a"], conf.slots["b"]
        assert (a.cpu, a.smt, a.ram_gb, a.models) == (14, True, 52.0, ("4090",))
        assert (b.cpu, b.smt, b.ram_gb, b.models) == (6, True, 52.0, ())

    def test_a_host_table_of_no_host_is_refused(self):
        with pytest.raises(ValueError, match="'c'"):
            FleetConf.from_dict(_toml("[slots.c]\ncpu = 6\n"))

    @pytest.mark.parametrize(
        ("model", "name", "want"),
        [
            ("3070", "NVIDIA GeForce RTX 3070", True),
            ("3070", "NVIDIA GeForce RTX 5070 Ti", False),
            ("4090", "NVIDIA GeForce RTX 4090", True),
            ("4060", "NVIDIA GeForce RTX 4090", False),
            ("5070ti", "NVIDIA GeForce RTX 5070 Ti", True),
            ("5070ti", "NVIDIA GeForce RTX 5070", False),
        ],
    )
    def test_a_gpu_matches_nvidia_smis_name(self, model, name, want):
        assert Gpu(index=0, model=model, mem_gb=1.0, jobs=1).matches(name) is want

    def test_the_head_must_be_a_host(self):
        d = tomllib.loads((REPO / "fleet.toml").read_text())
        with pytest.raises(ValueError, match="head"):
            FleetConf.from_dict({**d, "head": "elsewhere"})
