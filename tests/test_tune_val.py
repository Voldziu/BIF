"""`--tune-val`: the authors' 2020 grids, the winner on the validation split and both stages.

Nothing is trained: the CLI tests replace `execute` with a fake that writes made-up records.
"""

import argparse
import itertools
import logging
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from bif.checkpoints import G_CHECKPOINTS
from bif.reproduce import cli
from bif.reproduce.cells import SYN_GLOBAL, SYN_LOCAL, TAB_KEYS, base_hparams, build_matrix
from bif.reproduce.results import (
    VAL_SEEDS,
    grid_hparams,
    val_grid_hparams,
    val_tunable,
    val_winner,
    without_split,
)
from bif.reproduce.runner import RunSpec
from bif.reproduce.store import append_records, hp_hash, read_records
from bif.utils.logger import ROOT_LOGGER_NAME

MATRIX = {c.cell_id: c for c in build_matrix()}
SAMP, PE = MATRIX["t1/syn4/inst-samp"], MATRIX["t1/syn4/inst-pe"]

# configuration index -> (value on seed 0, value on seed 1); None is a failed run
Scores = Mapping[int, tuple[float | None, float | None]]


def rec(
    cell_id: str, hp: dict[str, Any], seed: int, value: float | None, **extra: Any
) -> dict[str, Any]:
    """A record with the fields the resume key, the winner and the report read."""
    return {
        "cell_id": cell_id,
        "k": None,
        "seed": seed,
        "value": value,
        "hparams": hp,
        "hp_hash": hp_hash(hp),
        "hp_source": "val-grid",
        "g_checkpoint": G_CHECKPOINTS.get(MATRIX[cell_id].dataset),
        "threads": 2,
        "env": "test-env",
        "git_commit": "abc1234",
        "timestamp": "2026-11-19T10:00:00+00:00",
        **extra,
    }


def grid_records(
    cell_id: str, scores: Scores, default: tuple[float | None, float | None] = (0.5, 0.5)
) -> list[dict[str, Any]]:
    """The whole validation grid of a cell on seeds 0 and 1, scored by `scores` or `default`."""
    grid = val_grid_hparams(MATRIX[cell_id])
    return [
        rec(cell_id, hp, s, scores.get(i, default)[s])
        for i, hp in enumerate(grid)
        for s in VAL_SEEDS
    ]


def test_val_grids_are_the_authors_2020_grids() -> None:
    samp, pe = val_grid_hparams(SAMP), val_grid_hparams(PE)
    assert len(samp) == 24 and len(pe) == 60
    # grid order: lr varies slowest
    assert [(hp["lr"], hp["epochs"], hp["num_Dir_samples"]) for hp in samp] == list(
        itertools.product([0.1, 0.01], [5, 10, 20, 50], [20, 50, 100])
    )
    assert {hp["batch"] for hp in samp} == {110}
    assert [(hp["lr"], hp["epochs"], hp["batch"]) for hp in pe] == list(
        itertools.product([0.01, 0.05, 0.1], [3, 5, 10, 20, 50], [10, 50, 110, 200])
    )
    # a point estimate draws no samples: num_Dir_samples keeps the params.yml value
    assert {hp["num_Dir_samples"] for hp in pe} == {base_hparams(PE)["num_Dir_samples"]}
    for cell, grid in ((SAMP, samp), (PE, pe)):
        base = base_hparams(cell)
        assert len({hp_hash(hp) for hp in grid}) == len(grid)
        for hp in grid:
            assert set(hp) == {*TAB_KEYS, "split"} and hp["split"] == "val"
            assert hp["kl_term"] == 0 and hp["alpha"] == base["alpha"]
            assert (hp["switch_nn"], hp["point_estimate"]) == (
                base["switch_nn"],
                base["point_estimate"],
            )
    assert (samp[0]["point_estimate"], pe[0]["point_estimate"]) == (0, 1)
    # the split is part of the hash: a selection run is never resumed as a test-set run
    assert not {hp_hash(hp) for hp in samp + pe} & {hp_hash(without_split(hp)) for hp in samp + pe}


def test_only_local_table1_cells_have_a_val_grid() -> None:
    local = sorted(c.cell_id for c in MATRIX.values() if val_tunable(c))
    assert local == sorted(
        f"t1/{ds}/{v}" for ds in SYN_GLOBAL + SYN_LOCAL for v in ("inst-samp", "inst-pe")
    )
    for cell_id in ("t1/xor/global", "t2/credit/local-paper-b1", "t4/mnist/local"):
        with pytest.raises(ValueError, match="val grid"):
            val_grid_hparams(MATRIX[cell_id])


def test_winner_has_the_best_mean_of_seeds_0_and_1() -> None:
    # configuration 3 is the best on seed 0 alone, configuration 7 on the mean
    recs = grid_records(SAMP.cell_id, {3: (0.95, 0.40), 7: (0.85, 0.75)})
    winner, reason = val_winner(SAMP, recs, threads=2)
    assert reason == "ok"
    assert winner == without_split(val_grid_hparams(SAMP)[7])
    assert winner is not None and "split" not in winner


def test_failed_configuration_loses() -> None:
    # configuration 2 has the best seed 0, but its seed 1 failed (non-finite switches)
    recs = grid_records(PE.cell_id, {2: (1.0, None), 5: (0.6, 0.6)})
    assert val_winner(PE, recs, threads=2) == (without_split(val_grid_hparams(PE)[5]), "ok")


def test_tie_goes_to_the_earlier_configuration() -> None:
    # binary fractions, so both means are exactly 0.5
    for scores in ({4: (0.5, 0.5), 9: (0.75, 0.25)}, {4: (0.75, 0.25), 9: (0.5, 0.5)}):
        recs = grid_records(SAMP.cell_id, scores, default=(0.25, 0.25))
        assert val_winner(SAMP, recs, threads=2) == (
            without_split(val_grid_hparams(SAMP)[4]),
            "ok",
        )


def test_incomplete_grid_has_no_winner() -> None:
    recs = grid_records(PE.cell_id, {})
    assert val_winner(PE, recs[:-1], threads=2) == (None, "incomplete")  # last lacks seed 1
    assert val_winner(PE, [], threads=2) == (None, "incomplete")
    other_threads = [{**r, "threads": 6} for r in recs]
    assert val_winner(PE, other_threads, threads=2) == (None, "incomplete")


def test_all_failed_grid_has_no_winner() -> None:
    recs = grid_records(SAMP.cell_id, {}, default=(0.9, None))
    assert val_winner(SAMP, recs, threads=2) == (None, "all_failed")


def test_newer_run_replaces_a_failed_one() -> None:
    recs = grid_records(SAMP.cell_id, {}, default=(0.5, None))
    hp = val_grid_hparams(SAMP)[6]
    rerun = rec(SAMP.cell_id, hp, 1, 0.7, timestamp="2026-11-19T11:00:00+00:00")  # --force
    assert val_winner(SAMP, [*recs, rerun], threads=2) == (without_split(hp), "ok")


class FakeExecute:
    """Stands in for `runner.execute`: keeps the calls and appends made-up records.

    Like the real one it skips runs already in the results file unless `force`; a spec for
    which `value` raises `RuntimeError` gets no record and an error, as a run that crashed.
    """

    def __init__(self, results: Path, value: Callable[[RunSpec], float | None]) -> None:
        self.results = results
        self.value = value
        self.calls: list[tuple[list[RunSpec], tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, specs: list[RunSpec], *args: Any, **kwargs: Any) -> list[str]:
        self.calls.append((specs, args, kwargs))
        force = args[4] if len(args) > 4 else kwargs.get("force", False)
        records = read_records(self.results)
        done = set() if force else {(r["cell_id"], r["hp_hash"], r["seed"]) for r in records}
        new, errors = [], []
        for s in specs:
            if (s.cell.cell_id, s.hp_hash, s.seed) in done:
                continue
            try:
                value = self.value(s)
            except RuntimeError as e:
                errors.append(f"{s.cell.cell_id} seed {s.seed} [{s.hp_hash}]: {e!r}")
                continue
            new.append(rec(s.cell.cell_id, s.hparams, s.seed, value, hp_source=s.hp_source))
        append_records(new, self.results)
        return errors


# the one configuration of each variant that scores best on the validation split
BEST = {
    "inst-samp": {"lr": 0.01, "epochs": 20, "num_Dir_samples": 50},
    "inst-pe": {"lr": 0.05, "epochs": 10, "batch": 50},
}


def fake_value(spec: RunSpec) -> float:
    """Selection runs score by how much of `BEST` they hit; the winner's test-set runs 0.99."""
    if spec.hp_source == "val-grid":
        hits = sum(bool(spec.hparams[key] == v) for key, v in BEST[spec.cell.variant].items())
        return 0.5 + 0.1 * hits + 0.01 * spec.seed
    return 0.99 if spec.hp_source == "val" else 0.6


def namespace(results: Path, force: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        threads_per_job=2, mnist_jobs=1, results=results, force=force, mem_budget=12.5
    )


def test_tune_val_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = tmp_path / "r.jsonl"
    xor = [MATRIX[f"t1/xor/{v}"] for v in ("global", "inst-samp", "inst-pe")]
    seeds = [0, 1, 2]
    # base and --tune records, which --tune-val must leave as they are
    others = [rec(c.cell_id, base_hparams(c), s, 0.6, hp_source="base") for c in xor for s in seeds]
    others += [
        rec(xor[1].cell_id, grid_hparams(xor[1])[0], s, 0.7, hp_source="grid") for s in seeds
    ]
    append_records(others, results)
    before = results.read_text()
    fake = FakeExecute(results, fake_value)
    monkeypatch.setattr(cli, "execute", fake)

    assert cli.run_tune_val(xor, seeds, namespace(results), 3) == []

    (grid, grid_args, grid_kwargs), (final, final_args, final_kwargs) = fake.calls
    # stage 1: each local cell's grid on the validation split, seeds 0 and 1; global is skipped
    assert len(grid) == (24 + 60) * 2
    assert {s.cell.cell_id for s in grid} == {"t1/xor/inst-samp", "t1/xor/inst-pe"}
    assert all(s.hparams["split"] == "val" and s.hp_source == "val-grid" for s in grid)
    assert {s.seed for s in grid} == {0, 1}
    # stage 2: the winner without the split, on the test set, every seed
    assert not any("split" in s.hparams for s in final)
    assert all(s.hp_source == "val" for s in final)
    assert sorted((s.cell.variant, s.seed) for s in final) == [
        (v, s) for v in ("inst-pe", "inst-samp") for s in seeds
    ]
    winners = {s.cell.variant: s.hparams for s in final}
    assert winners["inst-samp"] == {
        **base_hparams(xor[1]),
        "kl_term": 0,
        "batch": 110,
        "lr": 0.01,
        "epochs": 20,
        "num_Dir_samples": 50,
    }
    assert winners["inst-pe"] == {**base_hparams(xor[2]), "lr": 0.05, "epochs": 10, "batch": 50}
    # jobs, threads per job, MNIST jobs, results file, --force and the memory budget
    assert grid_args == final_args == (3, 2, 1, results, False)
    assert grid_kwargs == final_kwargs == {"mem_budget_gb": 12.5}
    # the records of other sources stay as they were; the new ones are appended
    assert results.read_text().startswith(before)
    sources = Counter(r["hp_source"] for r in read_records(results))
    assert sources == {"base": 9, "grid": 3, "val-grid": 168, "val": 6}

    # --force reaches both stages (they never share a run: the split is in the hash)
    assert cli.run_tune_val(xor, seeds, namespace(results, force=True), 3) == []
    assert [args[4] for _, args, _ in fake.calls[2:]] == [True, True]


@pytest.fixture
def log(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Records of the `bif` logger, which does not propagate to the root logger."""
    bif = logging.getLogger(ROOT_LOGGER_NAME)
    bif.addHandler(caplog.handler)
    yield caplog
    bif.removeHandler(caplog.handler)


def test_tune_val_warns_for_cells_without_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log: pytest.LogCaptureFixture
) -> None:
    results = tmp_path / "r.jsonl"
    samp, pe = MATRIX["t1/syn5/inst-samp"], MATRIX["t1/syn5/inst-pe"]
    crashed = val_grid_hparams(pe)[-1]

    def value(spec: RunSpec) -> float | None:
        if spec.hp_source != "val-grid":
            return 0.8
        if spec.cell is samp:
            return None  # every selection run of inst-samp has non-finite switches
        if spec.hparams == crashed and spec.seed == 1:
            raise RuntimeError("boom")  # inst-pe: one run crashed, so its grid is incomplete
        return 0.5

    fake = FakeExecute(results, value)
    monkeypatch.setattr(cli, "execute", fake)

    errors = cli.run_tune_val([samp, pe], [0, 1], namespace(results), 1)

    assert len(errors) == 1 and "t1/syn5/inst-pe seed 1" in errors[0]
    assert fake.calls[1][0] == []  # no winner, nothing on the test set
    assert "t1/syn5/inst-samp: every validation configuration failed (NaN/inf)" in log.text
    assert "t1/syn5/inst-pe: no complete validation grid, no val result" in log.text


def test_tune_val_option() -> None:
    parser = cli.make_parser()
    assert parser.parse_args(["--tune-val", "--cells", "t1/xor"]).tune_val is True
    assert parser.parse_args([]).tune_val is False


def test_main_tune_val_then_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results, report = tmp_path / "r.jsonl", tmp_path / "report.md"
    fake = FakeExecute(results, fake_value)
    monkeypatch.setattr(cli, "execute", fake)
    argv = ["--tune-val", "--cells", "t1/xor", "--seeds", "2", "--jobs", "1", "--report"]
    paths = ["--results", str(results), "--report-path", str(report)]
    monkeypatch.setattr(sys, "argv", ["bif-reproduce", *argv, *paths])

    cli.main()

    # the base series of the three xor cells first (as with --tune), then both stages
    assert [len(specs) for specs, _, _ in fake.calls] == [3 * 2, (24 + 60) * 2, 2 * 2]
    lines = report.read_text().splitlines()
    assert (
        "| Syn1 (xor) | inst, pe | na walidacji (lr=0.05, epochs=10, batch=50) | 0.990 ± 0.000 "
        "| 2/2 | 1.000 ± 0.000 | 0.020 | **ZGODNE** | \u2013 |"
    ) in lines
    assert "- Tab. 1 lokalne, bazowe hiperparametry: 0 / 12" in lines
    assert "- Tab. 1 lokalne, strojenie na walidacji: 2 / 12" in lines
