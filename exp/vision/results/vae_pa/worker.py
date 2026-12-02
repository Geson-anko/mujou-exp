"""Atomic-queue GPU worker and status monitor for the VAE -> PA experiments.

Designed to saturate all 9 GPUs across ``std-00``..``std-03`` (4x 4090 + 4x
4060) and ``mini-00`` (1x 5070 Ti):

- ``--role big`` (4090 and 5070 Ti): claims pending training jobs from
  ``<root>/spec.json`` using ``O_CREAT | O_EXCL`` locks on NAS; once no
  training job remains, immediately claims ready ``pa`` and ``inith-at-vae``
  evaluations (12 GiB VRAM for PCA fit on 262144-d encoder tokens).
- ``--role small`` (4060, 8 GiB): continuously claims ready ``vae``
  evaluations (``pa:vae_fn``, ~0.2 GiB VRAM) as checkpoints finish writing.

Checkpoint readiness is checked strictly via ``val.jsonl`` containing the
step row (``pa.py`` writes ``val.jsonl`` only after ``ckpt.save_eval`` has
finished), eliminating mtime heuristics. CPU ``lin`` and ``content`` steps
run on a background thread pool so the GPU moves directly to the next
``encode``.
"""

import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from exp.vision.jepa_iid import ckpt_steps

CONF_DEFAULT = "/nas/geson/mujou-exp/runs/v18c-long/v18c-lr1e-4-lam0.5-r0.5-s0"
SETS_DEFAULT = "/nas/geson/mujou-exp/runs/v18c-tlin"
DATA_VERSION_DEFAULT = "5e80d07769f5"
DATA_ROOT_DEFAULT = "/data/geson/mujou-exp/.fleet/data"
CKPT_STEPS = (0, 1000, 2000, 4000, 6000)


@dataclass(frozen=True)
class TrainSpec:
    name: str
    shape: str
    arm: str
    lr: str
    steps: int = 6000
    batch: int = 128
    seed: int = 0
    extra_args: tuple[str, ...] = ()
    program: str = "exp.vision.pa"
    eval_fn: str = "exp.vision.pa:h_fn"
    min_vram_gb: int = 0


def p1_specs() -> list[TrainSpec]:
    """The 8 pre-registered P1 runs ordered longest-first (LPT scheduling)."""
    return [
        TrainSpec("t8c8-S1-lr1e-4", "t8c8", "S1", "1e-4"),
        TrainSpec("t8c8-S1-lr1e-3", "t8c8", "S1", "1e-3"),
        TrainSpec("t8c8-T0-lr1e-4", "t8c8", "T0", "1e-4"),
        TrainSpec("t8c8-T0-lr1e-3", "t8c8", "T0", "1e-3"),
        TrainSpec("t16c32-S1-lr1e-4", "t16c32", "S1", "1e-4"),
        TrainSpec("t16c32-S1-lr1e-3", "t16c32", "S1", "1e-3"),
        TrainSpec("t16c32-T0-lr1e-4", "t16c32", "T0", "1e-4"),
        TrainSpec("t16c32-T0-lr1e-3", "t16c32", "T0", "1e-3"),
    ]


def p2_specs() -> list[TrainSpec]:
    """5 surgical P2 arms on t8c8 (VAE lr=1e-3), ordered longest-first."""
    return [
        TrainSpec(
            "p2-extrap-es-vis",
            "t8c8",
            "Es",
            "1e-3",
            extra_args=(
                "--pa-lr",
                "1e-4",
                "--pred-width",
                "128",
                "--pred-blocks",
                "1",
                "--vis-weight",
                "0.5",
            ),
        ),  # fmt: skip
        TrainSpec(
            "p2-extrap-es",
            "t8c8",
            "Es",
            "1e-3",
            extra_args=("--pa-lr", "1e-4", "--pred-width", "128", "--pred-blocks", "2"),
        ),
        TrainSpec(
            "p2-extrap-e1",
            "t8c8",
            "E1",
            "1e-3",
            extra_args=("--pa-lr", "1e-4", "--pred-width", "128", "--pred-blocks", "2"),
        ),
        TrainSpec(
            "p2-s1-thin",
            "t8c8",
            "S1",
            "1e-3",
            extra_args=("--pa-lr", "1e-4", "--pred-width", "128", "--pred-blocks", "1"),
        ),
        TrainSpec(
            "p2-s1-palr1e-5",
            "t8c8",
            "S1",
            "1e-3",
            extra_args=("--pa-lr", "1e-5"),
        ),
    ]


def p2b_specs() -> list[TrainSpec]:
    """5 orthogonal P2b arms on t8c8 (VAE lr=1e-3) testing pullback metric,
    LayerScale, causal temporal attention, and bounded multi-scale horizon."""
    return [
        TrainSpec(
            "p2b-pb-fs8-causal-vis",
            "t8c8",
            "Fs",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--s-max",
                "8",
                "--vis-weight",
                "0.1",
                "--pa-lr",
                "2e-4",
                "--pred-width",
                "128",
                "--pred-blocks",
                "2",
            ),
        ),
        TrainSpec(
            "p2b-pb-fs8-causal",
            "t8c8",
            "Fs",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--s-max",
                "8",
                "--pa-lr",
                "1e-4",
                "--pred-width",
                "128",
                "--pred-blocks",
                "2",
            ),
        ),
        TrainSpec(
            "p2b-pb-f1-causal",
            "t8c8",
            "F1",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--pa-lr",
                "1e-4",
                "--pred-width",
                "128",
                "--pred-blocks",
                "2",
            ),
        ),
        TrainSpec(
            "p2b-pb-e1-ls",
            "t8c8",
            "E1",
            "1e-3",
            extra_args=(
                "--pullback",
                "--layer-scale",
                "0.05",
                "--pa-lr",
                "1e-4",
                "--pred-width",
                "128",
                "--pred-blocks",
                "2",
            ),
        ),
        TrainSpec(
            "p2b-pb-e1",
            "t8c8",
            "E1",
            "1e-3",
            extra_args=(
                "--pullback",
                "--pa-lr",
                "1e-4",
                "--pred-width",
                "128",
                "--pred-blocks",
                "2",
            ),
        ),
    ]


def p2c_specs() -> list[TrainSpec]:
    """5 surgical P2c arms on t8c8 (VAE lr=1e-3, pullback, causal, no final LN)
    testing LinearKoopmanPredictor (D1/Ds) and no-final-LN F1."""
    return [
        TrainSpec(
            "p2c-ds16-lin-vis",
            "t8c8",
            "Ds",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "16",
                "--vis-weight",
                "0.25",
                "--pa-lr",
                "2e-4",
            ),
        ),
        TrainSpec(
            "p2c-ds8-lin",
            "t8c8",
            "Ds",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "8",
                "--pa-lr",
                "1e-4",
            ),
        ),
        TrainSpec(
            "p2c-d1-lin",
            "t8c8",
            "D1",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--pa-lr",
                "1e-4",
            ),
        ),
        TrainSpec(
            "p2c-f1-noln",
            "t8c8",
            "F1",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--pa-lr",
                "1e-4",
                "--pred-width",
                "128",
                "--pred-blocks",
                "1",
            ),
        ),
        TrainSpec(
            "p2c-ds8-lin-hi",
            "t8c8",
            "Ds",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.1",
                "--no-final-ln",
                "--s-max",
                "8",
                "--pa-lr",
                "3e-4",
            ),
        ),
    ]


def p2d_specs() -> list[TrainSpec]:
    """5 surgical P2d arms testing Lookahead Linear Koopman (Ls) on dense 0.8 s
    stacks (zero train-test shift, 100% of PA loss focused on frontier h_3)."""
    return [
        TrainSpec(
            "p2d-ls16-vis025",
            "t8c8",
            "Ls",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "16",
                "--vis-weight",
                "0.25",
                "--pa-lr",
                "2e-4",
            ),
        ),
        TrainSpec(
            "p2d-ls16-bidir",
            "t8c8",
            "Ls",
            "1e-3",
            extra_args=(
                "--pullback",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "16",
                "--vis-weight",
                "0.25",
                "--pa-lr",
                "2e-4",
            ),
        ),
        TrainSpec(
            "p2d-ls16-pa2e-4",
            "t8c8",
            "Ls",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "16",
                "--pa-lr",
                "2e-4",
            ),
        ),
        TrainSpec(
            "p2d-ls8-pa2e-4",
            "t8c8",
            "Ls",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "8",
                "--pa-lr",
                "2e-4",
            ),
        ),
        TrainSpec(
            "p2d-ls32-pa3e-4",
            "t8c8",
            "Ls",
            "1e-3",
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "32",
                "--vis-weight",
                "0.25",
                "--pa-lr",
                "3e-4",
            ),
        ),
    ]


def p3_specs() -> list[TrainSpec]:
    """P3 PC-ALM verification suite (3x PC-ALM on 4090s + Seed-2 BP on mini-00)
    evaluating Koopman predictive state_fn head-to-head against BP."""
    return [
        TrainSpec(
            "p3-pc-ls8-s0",
            "t8c8",
            "Ls",
            "1e-3",
            seed=0,
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "8",
                "--pa-lr",
                "2e-4",
            ),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:state_fn",
        ),
        TrainSpec(
            "p3-pc-ds16-vis-s0",
            "t8c8",
            "Ds",
            "1e-3",
            seed=0,
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "16",
                "--vis-weight",
                "0.25",
                "--pa-lr",
                "2e-4",
            ),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:state_fn",
        ),
        TrainSpec(
            "p3-pc-ls8-s2",
            "t8c8",
            "Ls",
            "1e-3",
            seed=2,
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "8",
                "--pa-lr",
                "2e-4",
            ),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:state_fn",
        ),
        TrainSpec(
            "p3-bp-ls8-s2",
            "t8c8",
            "Ls",
            "1e-3",
            seed=2,
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "8",
                "--pa-lr",
                "2e-4",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:state_fn",
        ),
        TrainSpec(
            "p3-pc-ds8-lin-hi-s0",
            "t8c8",
            "Ds",
            "1e-3",
            seed=0,
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.1",
                "--no-final-ln",
                "--s-max",
                "8",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:state_fn",
        ),
    ]


def p3_t16_specs() -> list[TrainSpec]:
    """P3 t16c32 verification suite (4x PC-ALM on 4090s + 1x BP on mini-00):
    tests whether t16c32 (sharper val_mse=0.0066) matches or beats t8c8 once
    paired with --pullback, LinearKoopmanPredictor, and state_fn."""
    return [
        TrainSpec(
            "t16-pc-ds8-lin-hi-s0",
            "t16c32",
            "Ds",
            "1e-3",
            seed=0,
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.1",
                "--no-final-ln",
                "--s-max",
                "8",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:state_fn",
        ),
        TrainSpec(
            "t16-pc-ls8-s0",
            "t16c32",
            "Ls",
            "1e-3",
            seed=0,
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "8",
                "--pa-lr",
                "2e-4",
            ),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:state_fn",
        ),
        TrainSpec(
            "t16-pc-ds16-vis-s0",
            "t16c32",
            "Ds",
            "1e-3",
            seed=0,
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.05",
                "--no-final-ln",
                "--s-max",
                "16",
                "--vis-weight",
                "0.25",
                "--pa-lr",
                "2e-4",
            ),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:state_fn",
        ),
        TrainSpec(
            "t16-pc-ds8-lin-hi-s2",
            "t16c32",
            "Ds",
            "1e-3",
            seed=2,
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.1",
                "--no-final-ln",
                "--s-max",
                "8",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:state_fn",
        ),
        TrainSpec(
            "t16-bp-ds8-lin-hi-s0",
            "t16c32",
            "Ds",
            "1e-3",
            seed=0,
            extra_args=(
                "--pullback",
                "--causal",
                "--layer-scale",
                "0.1",
                "--no-final-ln",
                "--s-max",
                "8",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:state_fn",
        ),
    ]


def v2s1a_specs() -> list[TrainSpec]:
    """VAE -> PA v2 Stage 1a (5 simultaneous runs across all 5 hosts):
    principled encoder norms (peri, hybrid, pre-qk, pre) with generalized
    spatiotemporal masks (Gs / G), standard ViT predictor, no LayerScale,
    and raw encoder output ``exp.vision.pa:h_fn``."""
    return [
        TrainSpec(
            "v2-peri-gs-t8",
            "t8c8",
            "Gs",
            "1e-3",
            extra_args=("--norm", "peri", "--s-max", "8", "--pa-lr", "3e-4"),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2-hyb-gs-t8",
            "t8c8",
            "Gs",
            "1e-3",
            extra_args=("--norm", "hybrid", "--s-max", "8", "--pa-lr", "3e-4"),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2-pqk-gs-t8",
            "t8c8",
            "Gs",
            "1e-3",
            extra_args=("--norm", "pre-qk", "--s-max", "8", "--pa-lr", "3e-4"),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2-pre-gs-t8",
            "t8c8",
            "Gs",
            "1e-3",
            extra_args=("--norm", "pre", "--s-max", "8", "--pa-lr", "3e-4"),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2-peri-g-t8",
            "t8c8",
            "G",
            "1e-3",
            extra_args=("--norm", "peri", "--pa-lr", "3e-4"),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
    ]


def v2s1b_specs() -> list[TrainSpec]:
    """VAE -> PA v2 Stage 1b (5 simultaneous runs across all 5 hosts):
    builds on the Stage 1a winner (HybridNorm + Gs) to test full-token
    visible+masked prediction (--vis-weight 0.5 / 1.0), pure encoder scaling
    (--enc-width 512 --enc-blocks 8), their synergy, and t16c32 under v2.
    Ordered longest-first (LPT) so 4090s claim the scaled 512x8 runs."""
    return [
        TrainSpec(
            "v2b-hyb-scale-vis05",
            "t8c8",
            "Gs",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pa-lr",
                "3e-4",
                "--enc-width",
                "512",
                "--enc-blocks",
                "8",
                "--vis-weight",
                "0.5",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2b-hyb-scale",
            "t8c8",
            "Gs",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pa-lr",
                "3e-4",
                "--enc-width",
                "512",
                "--enc-blocks",
                "8",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2b-hyb-vis05",
            "t8c8",
            "Gs",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pa-lr",
                "3e-4",
                "--vis-weight",
                "0.5",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2b-hyb-vis10",
            "t8c8",
            "Gs",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pa-lr",
                "3e-4",
                "--vis-weight",
                "1.0",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2b-hyb-t16-vis05",
            "t16c32",
            "Gs",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pa-lr",
                "3e-4",
                "--vis-weight",
                "0.5",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
    ]


def v2s2_specs() -> list[TrainSpec]:
    """VAE -> PA v2 Stage 2 (5 simultaneous runs across all 5 hosts, LPT order):
    generalized 2-stack dense spatiotemporal prediction (G2) with HybridNorm,
    thin standard ViT predictor (--pred-blocks 1/2), PC-ALM head-to-head,
    512x8 encoder scaling, and beta=2.0, evaluating raw ``exp.vision.pa:h_fn``."""
    return [
        TrainSpec(
            "v2g2-pc-hyb-pb1",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pred-blocks",
                "1",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2g2-hyb-pb1-s512",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pred-blocks",
                "1",
                "--enc-width",
                "512",
                "--enc-blocks",
                "8",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2g2-hyb-pb1",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pred-blocks",
                "1",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2g2-hyb-pb2",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pred-blocks",
                "2",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2g2-hyb-pb1-b2",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pred-blocks",
                "1",
                "--beta",
                "2.0",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
    ]


def v2s3_specs() -> list[TrainSpec]:
    """VAE -> PA v2 Stage 3 final verification wave (5 runs across all 5 hosts,
    LPT order): PC-ALM at 512x8 flagship scale, seed-2 replication at 512x8,
    beta=2.0 x 512x8, t16c32 under G2, and --pullback ablation under G2."""
    return [
        TrainSpec(
            "v2g2-pc-hyb-pb1-s512",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pred-blocks",
                "1",
                "--enc-width",
                "512",
                "--enc-blocks",
                "8",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2g2-hyb-pb1-s512-s2",
            "t8c8",
            "G2",
            "1e-3",
            seed=2,
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pred-blocks",
                "1",
                "--enc-width",
                "512",
                "--enc-blocks",
                "8",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2g2-hyb-pb1-s512-b2",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pred-blocks",
                "1",
                "--enc-width",
                "512",
                "--enc-blocks",
                "8",
                "--beta",
                "2.0",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2g2-hyb-pb1-t16",
            "t16c32",
            "G2",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pred-blocks",
                "1",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2g2-hyb-pb1-pb",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(
                "--norm",
                "hybrid",
                "--s-max",
                "8",
                "--pred-blocks",
                "1",
                "--pullback",
                "--pa-lr",
                "3e-4",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
    ]


def v2s4_specs() -> list[TrainSpec]:
    """Wave 4 (G2 reference `t8c8`, `HybridNorm`, `pred_blocks=1`, 512x8):
    fixed-length encoder mask tokens and TF32 / BF16 precision across PC-ALM and BP."""
    base = (
        "--norm",
        "hybrid",
        "--s-max",
        "8",
        "--pred-blocks",
        "1",
        "--enc-width",
        "512",
        "--enc-blocks",
        "8",
        "--pa-lr",
        "3e-4",
    )
    return [
        TrainSpec(
            "v2s4-pc-mt-bf16",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(*base, "--enc-mask-token", "--precision", "bf16"),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s4-pc-tf32",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(*base, "--precision", "tf32"),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s4-bp-mt-fp32",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(*base, "--enc-mask-token"),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s4-bp-mt-bf16",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(*base, "--enc-mask-token", "--precision", "bf16"),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s4-bp-tf32",
            "t8c8",
            "G2",
            "1e-3",
            extra_args=(*base, "--precision", "tf32"),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
    ]


def v2s5_specs() -> list[TrainSpec]:
    """Wave 5 (G2 `t8c8`, `HybridNorm`, `pred_blocks=1`, `--enc-mask-token`,
    `--precision bf16`, `--compile`): scale encoder width/depth up to ~1.02B
    at lower batch sizes (LPT order)."""
    base = (
        "--norm",
        "hybrid",
        "--s-max",
        "8",
        "--pred-blocks",
        "1",
        "--pred-width",
        "256",
        "--enc-mask-token",
        "--precision",
        "bf16",
        "--compile",
        "--pa-lr",
        "3e-4",
    )
    return [
        TrainSpec(
            "v2s5-bp-g1b-b32mb16",
            "t8c8",
            "G2",
            "1e-3",
            steps=6000,
            batch=32,
            min_vram_gb=20,
            extra_args=(
                *base,
                "--enc-width",
                "1536",
                "--enc-blocks",
                "36",
                "--micro-batch",
                "16",
                "--warmup",
                "1000",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s5-bp-h631-b32",
            "t8c8",
            "G2",
            "1e-3",
            steps=6000,
            batch=32,
            min_vram_gb=14,
            extra_args=(
                *base,
                "--enc-width",
                "1280",
                "--enc-blocks",
                "32",
                "--warmup",
                "1000",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s5-pc-l304-b32",
            "t8c8",
            "G2",
            "1e-3",
            steps=6000,
            batch=32,
            min_vram_gb=12,
            extra_args=(
                *base,
                "--enc-width",
                "1024",
                "--enc-blocks",
                "24",
                "--warmup",
                "1000",
            ),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s5-bp-l304-b32",
            "t8c8",
            "G2",
            "1e-3",
            steps=12000,
            batch=32,
            min_vram_gb=12,
            extra_args=(
                *base,
                "--enc-width",
                "1024",
                "--enc-blocks",
                "24",
                "--warmup",
                "1500",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s5-bp-b87-b64",
            "t8c8",
            "G2",
            "1e-3",
            steps=12000,
            batch=64,
            min_vram_gb=12,
            extra_args=(
                *base,
                "--enc-width",
                "768",
                "--enc-blocks",
                "12",
                "--warmup",
                "1500",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
    ]


def v2s6_specs() -> list[TrainSpec]:
    """Wave 6 (G2 `t8c8`, `HybridNorm`, `pred_blocks=1`, `--enc-mask-token`,
    `--precision bf16`, `--compile`): long-run horizon scaling (20k-60k steps)
    across 1.02B, 304M, 87M, and 26.5M (BP + PC-ALM)."""
    base = (
        "--norm",
        "hybrid",
        "--s-max",
        "8",
        "--pred-blocks",
        "1",
        "--pred-width",
        "256",
        "--enc-mask-token",
        "--precision",
        "bf16",
        "--compile",
        "--pa-lr",
        "3e-4",
        "--warmup",
        "2000",
    )
    return [
        TrainSpec(
            "v2s6-bp-g1b-20k",
            "t8c8",
            "G2",
            "1e-3",
            steps=20000,
            batch=32,
            min_vram_gb=20,
            extra_args=(
                *base,
                "--enc-width",
                "1536",
                "--enc-blocks",
                "36",
                "--micro-batch",
                "16",
            ),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s6-bp-l304-50k",
            "t8c8",
            "G2",
            "1e-3",
            steps=50000,
            batch=32,
            min_vram_gb=12,
            extra_args=(*base, "--enc-width", "1024", "--enc-blocks", "24"),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s6-bp-b87-60k",
            "t8c8",
            "G2",
            "1e-3",
            steps=60000,
            batch=64,
            min_vram_gb=12,
            extra_args=(*base, "--enc-width", "768", "--enc-blocks", "12"),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s6-bp-s512-60k",
            "t8c8",
            "G2",
            "1e-3",
            steps=60000,
            batch=128,
            min_vram_gb=12,
            extra_args=(*base, "--enc-width", "512", "--enc-blocks", "8"),
            program="exp.vision.pa",
            eval_fn="exp.vision.pa:h_fn",
        ),
        TrainSpec(
            "v2s6-pc-s512-30k",
            "t8c8",
            "G2",
            "1e-3",
            steps=30000,
            batch=128,
            min_vram_gb=12,
            extra_args=(*base, "--enc-width", "512", "--enc-blocks", "8"),
            program="exp.vision.pa_pc",
            eval_fn="exp.vision.pa:h_fn",
        ),
    ]


def _ckpt_name(step: int, batch: int = 128) -> str:
    return f"{step * batch * 0.1:07.1f}.pt"


def _clean_env(gpu: str, tag: str, data_root: str) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHON_GIL", None)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["MUJOU_EXP_DATA"] = data_root
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPYCACHEPREFIX"] = f"/tmp/pycache-vp-{tag}"
    return env


def _try_claim(lock_path: Path, payload: dict[str, Any]) -> bool:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    try:
        os.write(fd, (json.dumps(payload) + "\n").encode())
    finally:
        os.close(fd)
    return True


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def _val_steps(run_dir: Path) -> set[int]:
    val_file = run_dir / "val.jsonl"
    if not val_file.exists():
        return set()
    steps: set[int] = set()
    for line in val_file.read_text().splitlines():
        if not line.strip():
            continue
        try:
            steps.add(int(json.loads(line)["step"]))
        except json.JSONDecodeError, KeyError, ValueError:
            continue
    return steps


def _gpu_vram_gb(gpu: str) -> float:
    """Return total VRAM (GiB) of ``gpu`` via ``nvidia-smi``, or ``inf`` if unavailable."""
    dev_id = gpu.split(",")[0].strip()
    if not dev_id:
        return math.inf
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
                "-i",
                dev_id,
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return float(out.strip().splitlines()[0]) / 1024.0
    except OSError, ValueError, IndexError, subprocess.SubprocessError:
        return math.inf


def _load_specs(root: Path) -> list[TrainSpec]:
    spec_file = root / "spec.json"
    if not spec_file.exists():
        return p1_specs()
    raw = json.loads(spec_file.read_text())
    return [
        TrainSpec(
            name=r["name"],
            shape=r["shape"],
            arm=r["arm"],
            lr=str(r["lr"]),
            steps=int(r.get("steps", 6000)),
            batch=int(r.get("batch", 128)),
            seed=int(r.get("seed", 0)),
            extra_args=tuple(r.get("extra_args", ())),
            program=str(r.get("program", "exp.vision.pa")),
            eval_fn=str(r.get("eval_fn", "exp.vision.pa:h_fn")),
            min_vram_gb=int(r.get("min_vram_gb", 0)),
        )
        for r in raw
    ]


def _eval_done(eval_dir: Path, code: str) -> bool:
    return (eval_dir / "lin" / f"{code}.json").exists() and (
        eval_dir / "content" / f"{code}.json"
    ).exists()


def _should_keep_code(code: str, specs: Sequence[TrainSpec] | None = None) -> bool:
    """Return whether ``code`` is a step-0, final-step, or init-h@vae code."""
    if (
        code.endswith("-0")
        or code.endswith("-6000")
        or code.startswith("inith-at-vae-")
    ):
        return True
    if specs is not None:
        return any(code.endswith(f"-{s.steps}") for s in specs)
    return False


def _finalize_code_files(
    code: str,
    eval_dir: Path,
    mirror_codes: list[str],
    keep_final_codes: bool,
    specs: Sequence[TrainSpec] | None = None,
) -> None:
    """Mirror completed eval JSONs and keep or remove ``codes/<code>.pt``."""
    keep = keep_final_codes and _should_keep_code(code, specs)
    code_pt = eval_dir / "codes" / f"{code}.pt"
    for dst in mirror_codes:
        if dst == code:
            continue
        for sub in ("lin", "content"):
            src_p = eval_dir / sub / f"{code}.json"
            dst_p = eval_dir / sub / f"{dst}.json"
            if src_p.exists() and not dst_p.exists():
                shutil.copyfile(src_p, dst_p)
        if keep and code_pt.exists():
            dst_pt = eval_dir / "codes" / f"{dst}.pt"
            if not dst_pt.exists() and not dst_pt.is_symlink():
                try:
                    dst_pt.symlink_to(code_pt.name)
                except OSError:
                    shutil.copyfile(code_pt, dst_pt)
    if code_pt.exists() and not keep:
        code_pt.unlink()


def _run_cpu_post(
    code: str,
    eval_dir: Path,
    env: dict[str, str],
    mirror_codes: list[str],
    keep_final_codes: bool = False,
    specs: Sequence[TrainSpec] | None = None,
) -> tuple[str, int]:
    log_dir = eval_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cpu_env = env.copy()
    cpu_env["CUDA_VISIBLE_DEVICES"] = ""
    lin_log = log_dir / f"lin-{code}.log"
    cnt_log = log_dir / f"content-{code}.log"
    with lin_log.open("w") as f:
        r1 = subprocess.run(
            [sys.executable, "-m", "exp.vision.fnd_dyn", "lin",
             "--out", str(eval_dir), "--code", code],
            env=cpu_env, stdout=f, stderr=subprocess.STDOUT, check=False,
        )  # fmt: skip
    with cnt_log.open("w") as f:
        r2 = subprocess.run(
            [sys.executable, "-m", "exp.vision.fnd_guard", "content",
             "--out", str(eval_dir), "--code", code],
            env=cpu_env, stdout=f, stderr=subprocess.STDOUT, check=False,
        )  # fmt: skip
    rc = r1.returncode or r2.returncode
    if rc == 0:
        _finalize_code_files(code, eval_dir, mirror_codes, keep_final_codes, specs)
    return code, rc


def _opt_arg(ea: tuple[str, ...], flag: str, default: str | None = None) -> str | None:
    if flag in ea:
        idx = ea.index(flag)
        if idx + 1 < len(ea):
            return ea[idx + 1]
    return default


def _step0_key(spec: TrainSpec, pref: str) -> tuple[Any, ...]:
    """Equivalence key for step-0 code deduplication."""
    ea = spec.extra_args
    pb = "--pullback" in ea
    vae_width = _opt_arg(ea, "--vae-width", "64")
    if pref == "vae":
        return (spec.shape, spec.seed, pb, vae_width)
    causal = "--causal" in ea or spec.arm in ("D1", "Ds")
    ls = _opt_arg(ea, "--layer-scale")
    noln = "--no-final-ln" in ea
    norm = _opt_arg(ea, "--norm", "pre")
    enc_width = _opt_arg(ea, "--enc-width")
    enc_blocks = _opt_arg(ea, "--enc-blocks")
    pred_width = _opt_arg(ea, "--pred-width", "256")
    pred_blocks = _opt_arg(ea, "--pred-blocks", "4")
    enc_mt = "--enc-mask-token" in ea
    beta_raw = _opt_arg(ea, "--beta", "1.0")
    beta = float(beta_raw) if beta_raw is not None else 1.0
    return (
        spec.shape,
        spec.seed,
        pb,
        causal,
        ls,
        noln,
        norm,
        enc_width,
        enc_blocks,
        pred_width,
        pred_blocks,
        enc_mt,
        vae_width,
        beta,
        spec.program,
        spec.arm,
    )


def _spec_for_code(code: str, specs: Sequence[TrainSpec]) -> TrainSpec | None:
    """Resolve the owning ``TrainSpec`` of an evaluation ``code``."""
    for spec in sorted(specs, key=lambda s: len(s.name), reverse=True):
        if (
            code == f"inith-at-vae-{spec.name}"
            or code.startswith(f"pa-{spec.name}-")
            or code.startswith(f"vae-{spec.name}-")
        ):
            return spec
    return None


def _eval_tasks(
    root: Path, specs: list[TrainSpec], role: str
) -> list[tuple[str, str, str, list[str]]]:
    """Return ``(code, fn_spec, ckpt_arg, mirror_codes)`` for ready tasks."""
    eval_dir = root / "eval"
    runs_dir = root / "runs"
    tasks: list[tuple[str, str, str, list[str]]] = []

    prefixes = ("vae",) if role == "small" else ("pa",)
    # Small GPUs (8 GB) can also evaluate compact state_fn (14336-d, <1 GiB).
    if role == "small" and any(s.eval_fn.endswith(":state_fn") for s in specs):
        prefixes = ("vae", "pa")
    step_order = sorted(
        {st for s in specs for st in ckpt_steps(s.steps) if st > 0},
        reverse=True,
    )
    for pref in prefixes:
        # Step 0 deduplicated per exact step-0 code equivalence class.
        groups: dict[tuple[Any, ...], list[TrainSpec]] = {}
        for s in specs:
            if pref == "pa" and role == "small" and not s.eval_fn.endswith(":state_fn"):
                continue
            groups.setdefault(
                (*_step0_key(s, pref), s.eval_fn if pref == "pa" else ""), []
            ).append(s)
        for group in groups.values():
            fn = "exp.vision.pa:vae_fn" if pref == "vae" else group[0].eval_fn
            mirrors = [f"{pref}-{g.name}-0" for g in group]
            if all(_eval_done(eval_dir, m) for m in mirrors):
                continue
            for g in group:
                rdir = runs_dir / g.name
                ckpt = rdir / "ckpt" / _ckpt_name(0, g.batch)
                if 0 in _val_steps(rdir) and ckpt.exists():
                    code = f"{pref}-{g.name}-0"
                    tasks.append((code, fn, str(ckpt), mirrors))
                    break

        # Steps > 0 per run (prioritize final checkpoints first for fast verdict!).
        for step in step_order:
            for s in specs:
                if (
                    pref == "pa"
                    and role == "small"
                    and not s.eval_fn.endswith(":state_fn")
                ):
                    continue
                if step not in ckpt_steps(s.steps):
                    continue
                fn = "exp.vision.pa:vae_fn" if pref == "vae" else s.eval_fn
                code = f"{pref}-{s.name}-{step}"
                if _eval_done(eval_dir, code):
                    continue
                rdir = runs_dir / s.name
                ckpt = rdir / "ckpt" / _ckpt_name(step, s.batch)
                if step in _val_steps(rdir) and ckpt.exists():
                    tasks.append((code, fn, str(ckpt), []))

    for s in specs:
        if role == "small" and not s.eval_fn.endswith(":state_fn"):
            continue
        code = f"inith-at-vae-{s.name}"
        if _eval_done(eval_dir, code):
            continue
        rdir = runs_dir / s.name
        ck0 = rdir / "ckpt" / _ckpt_name(0, s.batch)
        ckf = rdir / "ckpt" / _ckpt_name(s.steps, s.batch)
        if s.steps in _val_steps(rdir) and ck0.exists() and ckf.exists():
            tasks.append((code, s.eval_fn, f"{ck0},{ckf}", []))
    return tasks


def _all_done(root: Path, specs: list[TrainSpec]) -> bool:
    eval_dir = root / "eval"
    state_dir = root / "state"
    for s in specs:
        if not (state_dir / "train-done" / f"{s.name}.json").exists():
            return False
        for step in ckpt_steps(s.steps):
            if not _eval_done(eval_dir, f"vae-{s.name}-{step}"):
                return False
            if not _eval_done(eval_dir, f"pa-{s.name}-{step}"):
                return False
        if not _eval_done(eval_dir, f"inith-at-vae-{s.name}"):
            return False
    return True


def _run_train(
    spec: TrainSpec,
    root: Path,
    gpu: str,
    micro_batch: int | None,
    data_version: str,
    data_root: str,
    worker_id: str,
) -> int:
    run_dir = root / "runs" / spec.name
    log_path = root / "logs" / f"train-{spec.name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", spec.program,
        "--hires-data", data_version,
        "--shape", spec.shape,
        "--arm", spec.arm,
        "--lr", spec.lr,
        "--steps", str(spec.steps),
        "--batch", str(spec.batch),
        "--seed", str(spec.seed),
        "--checkpoint-blocks",
        "--out", str(run_dir),
        *spec.extra_args,
    ]  # fmt: skip
    if (
        micro_batch is not None
        and spec.program == "exp.vision.pa"
        and "--micro-batch" not in spec.extra_args
    ):
        cmd += ["--micro-batch", str(micro_batch)]
    env = _clean_env(gpu, f"tr-{spec.name}", data_root)
    t0 = time.monotonic()
    with log_path.open("w") as f:
        f.write(f"worker={worker_id} host={socket.gethostname()} gpu={gpu} cmd={cmd}\n")
        f.flush()
        res = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - t0
    rec = {
        "name": spec.name,
        "worker": worker_id,
        "host": socket.gethostname(),
        "gpu": gpu,
        "micro_batch": micro_batch,
        "rc": res.returncode,
        "sec": round(elapsed, 1),
    }
    sub = "train-done" if res.returncode == 0 else "train-fail"
    _write_json_atomic(root / "state" / sub / f"{spec.name}.json", rec)
    return res.returncode


def _run_eval_gpu(
    code: str,
    fn: str,
    ckpt_arg: str,
    root: Path,
    gpu: str,
    conf: str,
    sets: str,
    data_version: str,
    data_root: str,
) -> int:
    eval_dir = root / "eval"
    log_path = eval_dir / "logs" / f"enc-{code}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "exp.vision.fnd_dyn", "encode",
        "--config", conf,
        "--sets", sets,
        "--out", str(eval_dir),
        "--device", "cuda",
        "--places", code, fn, ckpt_arg,
        "--pca",
        "--hires-data", data_version,
    ]  # fmt: skip
    env = _clean_env(gpu, f"ev-{code}", data_root)
    with log_path.open("w") as f:
        res = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    return res.returncode


def run_worker(args: argparse.Namespace) -> None:
    root = Path(args.root)
    state_dir = root / "state"
    worker_id = f"{args.host}-gpu{args.gpu}-{args.role}"
    hb_path = state_dir / "workers" / f"{worker_id}.json"
    specs = _load_specs(root)
    pending_cpu: list[Future[tuple[str, int]]] = []
    vram_gb = _gpu_vram_gb(args.gpu) if args.role == "big" else 0.0

    def heartbeat(status: str, task: str = "") -> None:
        _write_json_atomic(
            hb_path,
            {
                "worker": worker_id,
                "pid": os.getpid(),
                "status": status,
                "task": task,
                "ts": time.time(),
            },
        )

    def drain_cpu(wait: bool = False) -> None:
        keep: list[Future[tuple[str, int]]] = []
        for fut in pending_cpu:
            if wait or fut.done():
                code, rc = fut.result()
                sub = "eval-done" if rc == 0 else "eval-fail"
                _write_json_atomic(
                    state_dir / sub / f"{code}.json",
                    {"code": code, "worker": worker_id, "rc": rc, "ts": time.time()},
                )
            else:
                keep.append(fut)
        pending_cpu[:] = keep

    with ThreadPoolExecutor(max_workers=2) as cpu_pool:
        heartbeat("started")
        while not (root / "STOP").exists():
            drain_cpu(wait=False)
            specs = _load_specs(root)
            did_work = False

            # 1. Big GPUs prioritize training jobs first.
            if args.role == "big":
                for spec in specs:
                    if spec.min_vram_gb > 0 and vram_gb < spec.min_vram_gb:
                        continue
                    if (
                        args.micro_batch is not None
                        and spec.program == "exp.vision.pa_pc"
                    ):
                        continue
                    done_p = state_dir / "train-done" / f"{spec.name}.json"
                    fail_p = state_dir / "train-fail" / f"{spec.name}.json"
                    if done_p.exists() or fail_p.exists():
                        continue
                    lock = state_dir / "train-claims" / f"{spec.name}.lock"
                    if _try_claim(
                        lock,
                        {"worker": worker_id, "pid": os.getpid(), "ts": time.time()},
                    ):
                        heartbeat("training", spec.name)
                        _run_train(
                            spec, root, args.gpu, args.micro_batch,
                            args.data_version, args.data_root, worker_id,
                        )  # fmt: skip
                        did_work = True
                        break
                if did_work:
                    continue

            # 2. Claim any ready evaluation task for this role.
            for code, fn, ckpt_arg, mirrors in _eval_tasks(root, specs, args.role):
                if args.role == "big":
                    owner = _spec_for_code(code, specs)
                    if (
                        owner is not None
                        and owner.min_vram_gb > 0
                        and vram_gb < owner.min_vram_gb
                    ):
                        continue
                lock = state_dir / "eval-claims" / f"{code}.lock"
                if _try_claim(
                    lock, {"worker": worker_id, "pid": os.getpid(), "ts": time.time()}
                ):
                    heartbeat("encoding", code)
                    rc = _run_eval_gpu(
                        code, fn, ckpt_arg, root, args.gpu,
                        args.conf, args.sets, args.data_version, args.data_root,
                    )  # fmt: skip
                    if rc == 0:
                        env = _clean_env(args.gpu, f"cpu-{code}", args.data_root)
                        fut = cpu_pool.submit(
                            _run_cpu_post,
                            code,
                            root / "eval",
                            env,
                            mirrors,
                            args.keep_final_codes,
                            specs,
                        )
                        pending_cpu.append(fut)
                    else:
                        _write_json_atomic(
                            state_dir / "eval-fail" / f"{code}.json",
                            {"code": code, "worker": worker_id, "rc": rc, "stage": "encode"},
                        )  # fmt: skip
                    did_work = True
                    break

            if did_work:
                continue

            if _all_done(root, specs):
                drain_cpu(wait=True)
                heartbeat("finished")
                return

            # Also stop if all training jobs finished (or failed) and no evals left.
            all_tr_settled = all(
                (state_dir / "train-done" / f"{s.name}.json").exists()
                or (state_dir / "train-fail" / f"{s.name}.json").exists()
                for s in specs
            )
            if all_tr_settled and not _eval_tasks(root, specs, args.role):
                drain_cpu(wait=True)
                if not _eval_tasks(root, specs, args.role):
                    heartbeat("idle-done")
                    return

            heartbeat("waiting")
            time.sleep(args.poll)

        drain_cpu(wait=True)
        heartbeat("stopped")


def show_status(root: Path) -> None:
    specs = _load_specs(root)
    state_dir = root / "state"
    eval_dir = root / "eval"
    print(f"=== VAE-PA Status ({root}) ===")
    for s in specs:
        rdir = root / "runs" / s.name
        done = (state_dir / "train-done" / f"{s.name}.json").exists()
        fail = (state_dir / "train-fail" / f"{s.name}.json").exists()
        claimed = (state_dir / "train-claims" / f"{s.name}.lock").exists()
        st = "DONE" if done else "FAIL" if fail else "RUN " if claimed else "WAIT"
        step = 0
        elbo, pa, sec = "-", "-", "-"
        tr_log = rdir / "train.jsonl"
        if tr_log.exists():
            lines = [ln for ln in tr_log.read_text().splitlines() if ln.strip()]
            if lines:
                last = json.loads(lines[-1])
                step = int(last["step"])
                elbo = f"{last['elbo']:.3f}"
                pa = f"{last['pa']:.3f}"
                sec = f"{last['sec'] / 60:.1f}m"
        c_steps = ckpt_steps(s.steps)
        vae_n = sum(_eval_done(eval_dir, f"vae-{s.name}-{k}") for k in c_steps)
        pa_n = sum(_eval_done(eval_dir, f"pa-{s.name}-{k}") for k in c_steps)
        ctrl = int(_eval_done(eval_dir, f"inith-at-vae-{s.name}"))
        tot = len(c_steps)
        print(
            f"{s.name:20s} [{st}] step={step:5d}/{s.steps} "
            f"elbo={elbo:>7s} pa={pa:>6s} t={sec:>6s}  "
            f"eval vae={vae_n}/{tot} pa={pa_n}/{tot} ctrl={ctrl}/1"
        )
    wdir = state_dir / "workers"
    if wdir.exists():
        print("--- Workers ---")
        now = time.time()
        for p in sorted(wdir.glob("*.json")):
            w = json.loads(p.read_text())
            age = int(now - w["ts"])
            print(
                f"{w['worker']:24s} {w['status']:10s} {w.get('task', ''):24s} ({age}s ago)"
            )
    fdir = state_dir / "eval-fail"
    if fdir.exists() and any(fdir.glob("*.json")):
        print("--- Eval Failures ---")
        for p in sorted(fdir.glob("*.json")):
            print(p.read_text().strip())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="vae_pa_worker")
    sub = ap.add_subparsers(dest="cmd", required=True)

    init = sub.add_parser("init", help="write spec.json into root")
    init.add_argument("--root", required=True)
    init.add_argument(
        "--preset",
        choices=(
            "p1",
            "p2",
            "p2b",
            "p2c",
            "p2d",
            "p3",
            "p3t16",
            "v2s1a",
            "v2s1b",
            "v2s2",
            "v2s3",
            "v2s4",
            "v2s5",
            "v2s6",
        ),
        default="p1",
    )

    run = sub.add_parser("run", help="run a GPU worker loop")
    run.add_argument("--root", required=True)
    run.add_argument("--host", required=True)
    run.add_argument("--gpu", required=True)
    run.add_argument("--role", choices=("big", "small"), required=True)
    run.add_argument("--micro-batch", type=int, default=None)
    run.add_argument("--conf", default=CONF_DEFAULT)
    run.add_argument("--sets", default=SETS_DEFAULT)
    run.add_argument("--data-version", default=DATA_VERSION_DEFAULT)
    run.add_argument("--data-root", default=DATA_ROOT_DEFAULT)
    run.add_argument("--poll", type=float, default=15.0)
    run.add_argument(
        "--keep-final-codes",
        action="store_true",
        help="keep codes/<code>.pt for -0, -6000, and inith-at-vae- codes",
    )

    st = sub.add_parser("status", help="print progress summary")
    st.add_argument("--root", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "init":
        root = Path(args.root)
        root.mkdir(parents=True, exist_ok=True)
        presets = {
            "p1": p1_specs,
            "p2": p2_specs,
            "p2b": p2b_specs,
            "p2c": p2c_specs,
            "p2d": p2d_specs,
            "p3": p3_specs,
            "p3t16": p3_t16_specs,
            "v2s1a": v2s1a_specs,
            "v2s1b": v2s1b_specs,
            "v2s2": v2s2_specs,
            "v2s3": v2s3_specs,
            "v2s4": v2s4_specs,
            "v2s5": v2s5_specs,
            "v2s6": v2s6_specs,
        }
        chosen = presets[args.preset]()
        spec_data = [
            {
                "name": s.name,
                "shape": s.shape,
                "arm": s.arm,
                "lr": s.lr,
                "steps": s.steps,
                "batch": s.batch,
                "seed": s.seed,
                "extra_args": list(s.extra_args),
                "program": s.program,
                "eval_fn": s.eval_fn,
                **({"min_vram_gb": s.min_vram_gb} if s.min_vram_gb else {}),
            }
            for s in chosen
        ]
        _write_json_atomic(root / "spec.json", spec_data)
    elif args.cmd == "run":
        run_worker(args)
    else:
        show_status(Path(args.root))


if __name__ == "__main__":
    main()
