"""``fleet.toml``: the hosts, the paths and the slots of the fleet."""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["FleetConf", "Gpu", "SlotsConf", "default_path"]


@dataclass(frozen=True, kw_only=True)
class Gpu:
    """One GPU of a host: CUDA ``index``, ``model`` (a resource class such as
    ``"4090"``), the memory runs may take, and how many runs it takes at most."""

    index: int
    model: str
    mem_gb: float
    jobs: int

    def matches(self, name: str) -> bool:
        """Whether ``name`` (nvidia-smi's, such as ``"NVIDIA GeForce RTX 5070
        Ti"``) is of this model: ``model`` in it, without spaces or case."""
        return self.model.lower() in name.replace(" ", "").lower()


@dataclass(frozen=True, kw_only=True)
class SlotsConf:
    """What one host gives to runs: ``cpu`` physical cores (the others are left
    to the worker), both SMT threads of a core as two slots when ``smt``, a RAM
    budget, the GPUs, and optional per-host storage paths (``fast`` SSD,
    ``hdd`` bulk storage, and prepared ``data`` directory)."""

    cpu: int
    smt: bool
    ram_gb: float
    gpus: tuple[Gpu, ...]
    fast: Path | None = None
    hdd: Path | None = None
    data: Path | None = None

    @property
    def models(self) -> tuple[str, ...]:
        """The resource classes of the GPUs, in index order."""
        return tuple(g.model for g in self.gpus)


@dataclass(frozen=True, kw_only=True)
class FleetConf:
    """The fleet. ``root`` is host-local (bind-mounted at the same path in the
    container), ``nas`` is shared by all hosts; ``head`` answers the state
    queries and composes the configs at submission. ``slots`` has every host:
    the ``[slots]`` table, with the keys of ``[slots.<host>]`` replacing its own
    for that host."""

    nas: Path
    root: Path
    checkout: Path
    container: str
    user: str
    head: str
    hosts: tuple[str, ...]
    slots: Mapping[str, SlotsConf]

    @property
    def models(self) -> tuple[str, ...]:
        """The resource classes of the GPUs of all hosts, each once, in host
        order."""
        return tuple(dict.fromkeys(m for s in self.slots.values() for m in s.models))

    def fast_dir(self, host: str | None) -> Path | None:
        """Per-host fast SSD directory (``~/fast/...``), or ``None``."""
        if host is None or host not in self.slots:
            return None
        return self.slots[host].fast

    def hdd_dir(self, host: str | None) -> Path | None:
        """Per-host bulk HDD directory (``~/hdd/...``), or ``None``."""
        if host is None or host not in self.slots:
            return None
        return self.slots[host].hdd

    def runs_dir(self, host: str | None = None) -> Path:
        """Where running runs live on ``host``: ``<fast>/runs`` when ``fast`` is
        configured, else ``<root>/runs``."""
        fast = self.fast_dir(host)
        return fast / "runs" if fast is not None else self.root / "runs"

    def data_dir(self, host: str | None = None) -> Path:
        """Prepared data directory (``MUJOU_EXP_DATA``) on ``host``: explicit
        ``data``, else ``<fast>/data`` when ``fast`` is set, else ``<root>/data``."""
        if host is not None and host in self.slots:
            s = self.slots[host]
            if s.data is not None:
                return s.data
            if s.fast is not None:
                return s.fast / "data"
        return self.root / "data"

    def cargo_target_dir(self, host: str | None = None) -> Path:
        """Cargo build directory on ``host``: ``<fast>/cargo-target`` when
        ``fast`` is set, else ``<root>/cargo-target``."""
        fast = self.fast_dir(host)
        return fast / "cargo-target" if fast is not None else self.root / "cargo-target"

    @classmethod
    def load(cls, path: Path) -> FleetConf:
        """Read ``path`` (TOML)."""
        with path.open("rb") as f:
            return cls.from_dict(tomllib.load(f))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FleetConf:
        """The ``FleetConf`` of the parsed TOML ``d``; ``KeyError`` names a
        missing key."""
        hosts = tuple(str(h) for h in d["hosts"])
        if d["head"] not in hosts:
            raise ValueError(f"head {d['head']!r} is not one of the hosts {hosts}")
        table = dict(d["slots"])
        own = {k: table.pop(k) for k, v in list(table.items()) if isinstance(v, dict)}
        if unknown := sorted(set(own) - set(hosts)):
            raise ValueError(f"[slots.<host>] of {unknown}: not hosts {hosts}")
        slots = {h: _slots({**table, **own.get(h, {})}) for h in hosts}
        return cls(
            nas=Path(d["nas"]),
            root=Path(d["root"]),
            checkout=Path(d["checkout"]),
            container=str(d["container"]),
            user=str(d["user"]),
            head=str(d["head"]),
            hosts=hosts,
            slots=slots,
        )


def _opt_path(v: Any) -> Path | None:
    return Path(str(v)) if v else None


def _slots(s: Mapping[str, Any]) -> SlotsConf:
    return SlotsConf(
        cpu=int(s["cpu"]),
        smt=bool(s.get("smt", False)),
        ram_gb=float(s["ram_gb"]),
        gpus=tuple(
            Gpu(
                index=int(g["index"]),
                model=str(g["model"]),
                mem_gb=float(g["mem_gb"]),
                jobs=int(g["jobs"]),
            )
            for g in s.get("gpus", [])
        ),
        fast=_opt_path(s.get("fast")),
        hdd=_opt_path(s.get("hdd")),
        data=_opt_path(s.get("data")),
    )


def default_path() -> Path:
    """``fleet.toml`` at the root of the checkout or snapshot this module is in."""
    return Path(__file__).resolve().parents[3] / "fleet.toml"
