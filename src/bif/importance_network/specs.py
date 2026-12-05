"""Runs of the importance-network experiment: the validation grid, the test runs, the paper row.

Specs sharing (stage, seed) are adjacent, because one model g is trained per (seed, split) and
every candidate of that pair gets a copy of it (decision 4).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

LEARNING_RATES = (1e-3, 3e-3, 1e-2)
VAL_SEEDS = (0, 1)  # as `bif.reproduce.results.VAL_SEEDS`
TEST_SEEDS = (0, 1, 2, 3, 4)
PAPER_LR = 3e-3  # the default of bif-mnist, the paper row of Tab. 4
PAPER_CANDIDATE = "mlp-paper"

Stage = Literal["val", "test", "paper"]


@dataclass(frozen=True)
class RunSpec:
    candidate: str
    lr: float
    stage: Stage
    seed: int


def _unique(candidates: Sequence[str]) -> list[str]:
    names = list(candidates)
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate candidates: {duplicates}")
    return names


def stage1_specs(candidates: Sequence[str]) -> list[RunSpec]:
    """Every candidate at every learning rate on the validation split, seeds `VAL_SEEDS`."""
    names = _unique(candidates)
    return [
        RunSpec(name, lr, "val", seed)
        for seed in VAL_SEEDS
        for name in names
        for lr in LEARNING_RATES
    ]


def stage2_specs(
    chosen_lr: Mapping[str, float], seeds: Sequence[int] = TEST_SEEDS
) -> list[RunSpec]:
    """Every candidate at its learning rate chosen in stage 1, on the test set."""
    return [RunSpec(name, lr, "test", seed) for seed in seeds for name, lr in chosen_lr.items()]


def paper_specs(seeds: Sequence[int] = TEST_SEEDS) -> list[RunSpec]:
    """The paper row: `mlp-paper` at the paper's learning rate, untuned (decision 6)."""
    return [RunSpec(PAPER_CANDIDATE, PAPER_LR, "paper", seed) for seed in seeds]
