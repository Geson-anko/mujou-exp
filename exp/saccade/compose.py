"""Hydra Compose API wrapper for ``exp/saccade`` configs.

Exposes ``compose(overrides) -> SaccadeConf``, ``to_dict(conf)``, and
``from_dict(d)`` matching ``exp.lib.fleet.jobs.compose_configs``.
"""

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from hydra import compose as hydra_compose, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from exp.saccade.schema import SaccadeConf, register_schema

__all__ = ["CONFIG_MODULE", "compose", "from_dict", "to_dict"]

CONFIG_MODULE = "exp.saccade.conf"


def compose(overrides: Sequence[str] = ()) -> SaccadeConf:
    """Compose ``conf/run.yaml`` with Hydra ``overrides`` into a ``SaccadeConf``."""
    GlobalHydra.instance().clear()
    register_schema()
    with initialize_config_module(config_module=CONFIG_MODULE, version_base="1.3"):
        cfg = hydra_compose(config_name="run", overrides=list(overrides))
    return _to_saccade_conf(cfg)


def to_dict(conf: SaccadeConf) -> dict[str, Any]:
    """Convert ``SaccadeConf`` to a plain JSON-serializable dictionary."""
    return dataclasses.asdict(conf)


def from_dict(d: Mapping[str, Any]) -> SaccadeConf:
    """Reconstruct and schema-validate a ``SaccadeConf`` from a dict."""
    return _to_saccade_conf(OmegaConf.merge(OmegaConf.structured(SaccadeConf), dict(d)))


def _to_saccade_conf(cfg: Any) -> SaccadeConf:
    conf = OmegaConf.to_object(cfg)
    if not isinstance(conf, SaccadeConf):
        raise TypeError(f"expected SaccadeConf, got {type(conf).__name__}")
    return conf
