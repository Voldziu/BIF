"""Run specifications of the importance-network experiment (`bif.importance_network.specs`)."""

from itertools import groupby

import pytest

from bif.importance_network.specs import (
    LEARNING_RATES,
    PAPER_LR,
    TEST_SEEDS,
    VAL_SEEDS,
    RunSpec,
    paper_specs,
    stage1_specs,
    stage2_specs,
)

NAMES = [f"cand-{i}" for i in range(13)]


def _groups_are_contiguous(specs: list[RunSpec]) -> bool:
    """Every (stage, seed) appears as one block, so one g serves all its runs."""
    keys = [key for key, _ in groupby(specs, key=lambda s: (s.stage, s.seed))]
    return len(keys) == len(set(keys))


def test_constants() -> None:
    assert LEARNING_RATES == (1e-3, 3e-3, 1e-2)
    assert VAL_SEEDS == (0, 1)
    assert TEST_SEEDS == (0, 1, 2, 3, 4)
    assert PAPER_LR == 3e-3


def test_stage1_is_the_full_grid_on_the_validation_seeds() -> None:
    specs = stage1_specs(NAMES)
    assert len(specs) == 78
    assert len(set(specs)) == 78
    assert {s.stage for s in specs} == {"val"}
    assert {(s.candidate, s.lr, s.seed) for s in specs} == {
        (c, lr, seed) for c in NAMES for lr in LEARNING_RATES for seed in VAL_SEEDS
    }
    assert _groups_are_contiguous(specs)


def test_stage2_runs_the_chosen_rate_on_the_test_seeds() -> None:
    chosen = {name: LEARNING_RATES[i % 3] for i, name in enumerate(NAMES)}
    specs = stage2_specs(chosen)
    assert len(specs) == 65
    assert {s.stage for s in specs} == {"test"}
    assert {(s.candidate, s.lr, s.seed) for s in specs} == {
        (c, lr, seed) for c, lr in chosen.items() for seed in TEST_SEEDS
    }
    assert _groups_are_contiguous(specs)


def test_paper_row_is_mlp_paper_at_the_paper_rate() -> None:
    specs = paper_specs()
    assert specs == [RunSpec("mlp-paper", PAPER_LR, "paper", seed) for seed in TEST_SEEDS]


def test_seeds_can_be_narrowed() -> None:
    assert len(stage2_specs({"a": 1e-3}, seeds=(0, 1))) == 2
    assert len(paper_specs(seeds=(3,))) == 1


def test_duplicate_candidates_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        stage1_specs(["a", "b", "a"])
