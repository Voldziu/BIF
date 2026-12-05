"""Memory estimate, LPT order and the memory-budget scheduler of `bif-reproduce`.

Scheduler tests read the in-flight bookkeeping from the log lines of `execute`, not from
the timing of the worker processes.
"""

import logging
import os
import random
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from bif.checkpoints import G_CHECKPOINTS
from bif.paths import DATA_DIR
from bif.reproduce import cli, memory, runner
from bif.reproduce.cells import base_hparams, build_matrix
from bif.reproduce.results import grid_hparams
from bif.reproduce.runner import GroupResult, RunSpec, execute, group_runs
from bif.reproduce.store import read_records
from bif.run import build_args, synthetic
from bif.train_network import get_data
from bif.utils.logger import ROOT_LOGGER_NAME

MATRIX = {c.cell_id: c for c in build_matrix()}
START = re.compile(
    r"started.*?: (?P<label>.*); estimate .* in flight: (?P<n>\d+) of \d+ jobs, (?P<gb>\S+) of"
)
PEAK = re.compile(r"peak in flight: (?P<n>\d+) of \d+ jobs, (?P<gb>\S+) of")


def spec(cell_id: str, seed: int) -> RunSpec:
    cell = MATRIX[cell_id]
    return RunSpec(cell, base_hparams(cell), seed)


def fake_group(specs: list[RunSpec], threads: int, commit: str) -> GroupResult:
    """Records without running anything (spawned workers import it from this module)."""
    return GroupResult(
        records=[
            {
                "cell_id": s.cell.cell_id,
                "dataset": s.cell.dataset,
                "hp_hash": s.hp_hash,
                "seed": s.seed,
                "threads": threads,
                "k": None,
                "value": 0.5,
                "g_checkpoint": G_CHECKPOINTS.get(s.cell.dataset),
            }
            for s in specs
        ]
    )


def dying_group(specs: list[RunSpec], threads: int, commit: str) -> GroupResult:
    os._exit(1)


def dying_nonlinear_group(specs: list[RunSpec], threads: int, commit: str) -> GroupResult:
    """Kills its process for nonlinear_additive, returns fake records for other datasets."""
    if specs[0].cell.dataset == "nonlinear_additive":
        os._exit(1)
    return fake_group(specs, threads, commit)


@pytest.fixture
def log(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Records of the `bif` logger, which does not propagate to the root logger."""
    bif = logging.getLogger(ROOT_LOGGER_NAME)
    bif.addHandler(caplog.handler)
    yield caplog
    bif.removeHandler(caplog.handler)


def starts(log: pytest.LogCaptureFixture) -> list[tuple[str, int, float]]:
    """(label, groups in flight, GB in flight) when each group started."""
    found = filter(None, (START.search(r.getMessage()) for r in log.records))
    return [(m["label"], int(m["n"]), float(m["gb"])) for m in found]


def peak(log: pytest.LogCaptureFixture) -> tuple[int, float]:
    """The most groups and GB in flight at once, from the summary of the series."""
    (m,) = filter(None, (PEAK.search(r.getMessage()) for r in log.records))
    return int(m["n"]), float(m["gb"])


def run_fake(specs: list[RunSpec], jobs: int, budget: float, results: Path) -> None:
    assert execute(specs, jobs, 2, 1, results, worker=fake_group, mem_budget_gb=budget) == []
    assert len(read_records(results)) == len(specs)


@pytest.mark.parametrize("dataset", list(memory.N_TRAIN))
def test_split_sizes_match_the_data(dataset: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if dataset == "credit" and not (DATA_DIR / "Kaggle_Credit" / "creditcard.csv").exists():
        pytest.skip("no credit data (not in the repository)")
    # get_data generates synthetic data anew and saves it into data/synthetic (partly tracked)
    monkeypatch.setattr(np, "save", lambda *args, **kwargs: None)
    X, Xtst, *_ = get_data(build_args({"dataset": dataset}), synthetic)
    assert (len(X), len(Xtst)) == (memory.N_TRAIN[dataset], memory.N_TEST[dataset])


def test_estimate_follows_the_rows_of_g() -> None:
    samp, pe = spec("t1/nonlinear_additive/inst-samp", 0), spec("t1/nonlinear_additive/inst-pe", 0)
    hp = samp.hparams
    s = hp["num_Dir_samples"]
    rows = (
        memory.K_TRAIN * hp["batch"] * s + memory.K_TEST * memory.N_TEST["nonlinear_additive"] * s
    )
    expected = memory.MARGIN * (memory.BASE_GB + rows * 200 * 4 / 2**30)
    assert memory.estimate_gb([samp]) == pytest.approx(expected)
    assert memory.samples(samp) == s and memory.samples(pe) == 1  # point estimate: one row
    # runs of a group go one after another: the heaviest one counts
    assert memory.estimate_gb([pe, samp]) == memory.estimate_gb([samp]) > memory.estimate_gb([pe])
    mnist = spec("t4/mnist/local", 0)
    assert memory.estimate_gb([mnist]) == pytest.approx(memory.MARGIN * memory.MNIST_GB)


# Peak memory in MB (2**20 B) of one run of every cell with base hyperparameters: the larger of
# ru_maxrss and the physical footprint, measured on an M5 Pro for task 1.2 of
# optimize-reproduce-runtime, the sampling cells again for tasks 4.5 and 4.7 after torch.no_grad
# and S without model g in the test (tables in its design.md, Context).
MEASURED_PEAK_MB = {
    "t1/xor/global": 433,
    "t1/xor/inst-pe": 422,
    "t1/xor/inst-samp": 617,
    "t1/orange_skin/global": 434,
    "t1/orange_skin/inst-pe": 446,
    "t1/orange_skin/inst-samp": 617,
    "t1/nonlinear_additive/global": 437,
    "t1/nonlinear_additive/inst-pe": 447,
    "t1/nonlinear_additive/inst-samp": 4991,
    "t1/syn4/inst-pe": 449,
    "t1/syn4/inst-samp": 1638,
    "t1/syn5/inst-pe": 448,
    "t1/syn5/inst-samp": 2234,
    "t1/syn6/inst-pe": 448,
    "t1/syn6/inst-samp": 3823,
    "t2/adult_short/global": 497,
    "t2/adult_short/local-paper-b1": 524,
    "t2/adult_short/local-params": 3285,
    "t2/credit/global": 749,
    "t2/credit/local-paper-b1": 749,
    "t2/credit/local-params": 3020,
    "t4/mnist/local": 658,
}


def test_estimate_covers_the_measured_peak() -> None:
    assert set(MEASURED_PEAK_MB) == set(MATRIX)
    for cell_id, measured in MEASURED_PEAK_MB.items():
        estimate_mb = memory.estimate_gb([spec(cell_id, 0)]) * memory.GB / memory.MB
        assert estimate_mb >= measured, cell_id


def test_units() -> None:
    ram = memory.physical_ram_gb()
    assert memory.default_budget_gb() == pytest.approx(0.7 * ram)
    # ru_maxrss of this process in MB lies between a bare interpreter and the whole RAM
    assert 10 < memory.peak_rss_mb() < ram * 1024


def test_heaviest_groups_first() -> None:
    """Credit (20 epochs, 500 samples) runs before xor (5 epochs, 200 samples)."""
    cells = ["t1/xor/global", "t1/xor/inst-samp", "t2/credit/local-params", "t2/credit/global"]
    groups = group_runs([spec(c, s) for s in (0, 1) for c in cells])
    ordered = memory.order_groups(groups)
    assert [g[0].cell.dataset for g in ordered] == ["credit", "credit", "xor", "xor"]


def test_order_does_not_depend_on_the_input_order() -> None:
    specs = [spec(c.cell_id, s) for c in MATRIX.values() for s in (0, 1, 2)]
    groups = group_runs(specs)
    shuffled = list(groups)
    random.Random(0).shuffle(shuffled)
    ordered = memory.order_groups(groups)
    assert memory.order_groups(shuffled) == memory.order_groups(groups[::-1]) == ordered
    costs = [memory.group_cost(g) for g in ordered]
    assert costs == sorted(costs, reverse=True)


def test_equal_cost_grid_groups_have_a_fixed_order() -> None:
    cell = MATRIX["t1/xor/inst-samp"]
    groups = group_runs([RunSpec(cell, hp, 0, "grid") for hp in grid_hparams(cell)])
    assert len(groups) == 18
    ordered = memory.order_groups(groups)
    assert memory.order_groups(groups[::-1]) == ordered
    costs = [memory.group_cost(g) for g in ordered]
    assert costs == sorted(costs, reverse=True)
    assert len(set(costs)) == 2  # lr and alpha do not change the cost, epochs do
    ties = [g[0].hp_hash for g in ordered if g[0].hparams["epochs"] == 10]
    assert len(ties) == 9 and ties == sorted(ties)


def test_heavy_groups_are_limited_by_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(runner, "estimate_gb", lambda group: 5.0)
    specs = [spec("t1/nonlinear_additive/inst-samp", s) for s in range(4)]
    run_fake(specs, 9, 16, tmp_path / "r.jsonl")
    assert peak(log) == (3, 15.0)


def test_light_groups_run_wide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(runner, "estimate_gb", lambda group: 0.5)
    run_fake([spec("t1/xor/inst-samp", s) for s in range(10)], 9, 16, tmp_path / "r.jsonl")
    assert peak(log)[0] == 9  # every job busy, never more


def test_group_above_the_budget_runs_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log: pytest.LogCaptureFixture
) -> None:
    def estimate(group: list[RunSpec]) -> float:
        return 20.0 if group[0].cell.dataset == "nonlinear_additive" else 2.0

    monkeypatch.setattr(runner, "estimate_gb", estimate)
    specs = [spec("t1/nonlinear_additive/inst-samp", 0)] + [
        spec("t1/xor/inst-samp", s) for s in range(3)
    ]
    run_fake(specs, 4, 16, tmp_path / "r.jsonl")
    started = starts(log)
    assert [(n, gb) for label, n, gb in started if "nonlinear_additive" in label] == [(1, 20.0)]
    # a group started while it ran would have seen more than the budget in flight
    assert all(gb <= 16 for label, _, gb in started if "nonlinear_additive" not in label)
    warnings = [r.getMessage() for r in log.records if r.levelno == logging.WARNING]
    assert any("exceeds the memory budget" in w for w in warnings)


def test_mnist_groups_are_limited_by_mnist_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(runner, "estimate_gb", lambda group: 1.0)
    monkeypatch.setattr(runner, "prefetch_mnist", lambda: None)
    specs = [spec("t4/mnist/local", s) for s in (0, 1)] + [
        spec("t1/xor/inst-samp", s) for s in (0, 1)
    ]
    run_fake(specs, 4, 16, tmp_path / "r.jsonl")  # mnist_jobs=1
    assert peak(log)[0] == 3  # one MNIST group and both xor groups


def test_group_whose_worker_always_dies_is_reported(
    tmp_path: Path, log: pytest.LogCaptureFixture
) -> None:
    results = tmp_path / "r.jsonl"
    errors = execute([spec("t1/xor/inst-samp", 0)], 2, 2, 1, results, worker=dying_group)
    assert len(errors) == 1 and "worker crashed" in errors[0]
    assert read_records(results) == []
    assert len(starts(log)) == runner.MAX_POOL_ROUNDS


def test_dying_worker_fails_only_its_own_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(runner, "estimate_gb", lambda group: 1.0)
    results = tmp_path / "r.jsonl"
    xor = [spec("t1/xor/inst-samp", s) for s in range(3)]
    specs = [spec("t1/nonlinear_additive/inst-samp", 0), *xor]
    errors = execute(specs, 4, 2, 1, results, worker=dying_nonlinear_group)
    assert len(errors) == 1 and "nonlinear_additive" in errors[0] and "worker crashed" in errors[0]
    assert {(r["cell_id"], r["seed"]) for r in read_records(results)} == {
        (s.cell.cell_id, s.seed) for s in xor
    }
    labels = [label for label, _, _ in starts(log)]
    assert sum("nonlinear_additive" in label for label in labels) == runner.MAX_POOL_ROUNDS
    assert sum("t1/xor" in label for label in labels) == len(xor)  # each xor group once


def test_series_log_shows_the_budget(tmp_path: Path, log: pytest.LogCaptureFixture) -> None:
    specs = [spec("t1/xor/inst-samp", 0)]
    execute(specs, 1, 2, 1, tmp_path / "a.jsonl", worker=fake_group, mem_budget_gb=12.5)
    assert "memory budget 12.5 GB," in log.text
    execute(specs, 1, 2, 1, tmp_path / "b.jsonl", worker=fake_group)
    assert f"memory budget {memory.default_budget_gb():.1f} GB (default: 70% of" in log.text


def test_mem_budget_option() -> None:
    parser = cli.make_parser()
    assert parser.parse_args([]).mem_budget is None
    assert parser.parse_args(["--mem-budget", "12.5"]).mem_budget == 12.5
    for bad in ("0", "-4", "nan"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--mem-budget", bad])
