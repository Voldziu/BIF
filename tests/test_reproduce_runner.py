import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from reference import check_reference

from bif.checkpoints import G_CHECKPOINTS
from bif.models.switch_MLP import Model_switchlearning
from bif.reproduce import cli, runner
from bif.reproduce.cells import Cell, base_hparams, build_matrix, select_cells
from bif.reproduce.criterion import load_reference
from bif.reproduce.results import grid_hparams, grid_winner, needs_tuning, pick_winner
from bif.reproduce.runner import GroupResult, RunSpec, execute
from bif.reproduce.store import append_records, hp_hash, read_records, run_key
from bif.run import NonFiniteSwitchesError, build_args, run_multi_k

MATRIX = {c.cell_id: c for c in build_matrix()}
# a short training keeps the runner tests fast; equality checks do not need converged switches
FAST = {"epochs": 1, "num_Dir_samples": 20}


def fast_spec(cell_id: str, seed: int) -> RunSpec:
    cell = MATRIX[cell_id]
    return RunSpec(cell, {**base_hparams(cell), **FAST}, seed)


def test_matrix() -> None:
    assert len(MATRIX) == 22
    assert "t1/syn4/global" not in MATRIX
    assert {c.variant for c in MATRIX.values() if c.dataset == "syn6"} == {"inst-samp", "inst-pe"}
    xor_pe = base_hparams(MATRIX["t1/xor/inst-pe"])
    xor_samp = base_hparams(MATRIX["t1/xor/inst-samp"])
    assert (xor_pe["switch_nn"], xor_pe["point_estimate"], xor_pe["kl_term"]) == (1, 1, 0)
    # inst-pe has no KL even where params.yml sets kl_term: 1 (Appendix B.1)
    assert base_hparams(MATRIX["t1/nonlinear_additive/inst-pe"])["kl_term"] == 0
    # orange_skin already had kl_term 0, so its inst-pe records keep their hash
    assert hp_hash(base_hparams(MATRIX["t1/orange_skin/inst-pe"])) == "cb480202b3"
    for key in ("lr", "epochs", "batch", "alpha", "num_Dir_samples"):
        assert xor_pe[key] == xor_samp[key]
    b1 = base_hparams(MATRIX["t2/credit/local-paper-b1"])
    assert (b1["point_estimate"], b1["kl_term"]) == (1, 0)
    assert MATRIX["t2/credit/local-params"].ks == [1, 3, 5]


def test_select_cells() -> None:
    cells = list(MATRIX.values())
    assert len(select_cells(cells, "table1")) == 15
    assert len(select_cells(cells, "credit")) == 3
    assert [c.cell_id for c in select_cells(cells, "t4")] == ["t4/mnist/local"]
    assert len(select_cells(cells, "all")) == 22


def test_resume_skips_done_runs(tmp_path: Path) -> None:
    results = tmp_path / "r.jsonl"
    spec = fast_spec("t1/xor/inst-samp", 0)
    assert execute([spec], jobs=1, threads=2, mnist_jobs=1, results=results) == []
    n = len(read_records(results))
    assert n == 1
    execute([spec], jobs=1, threads=2, mnist_jobs=1, results=results)
    assert len(read_records(results)) == n  # nothing recomputed
    execute([spec], jobs=1, threads=2, mnist_jobs=1, results=results, force=True)
    assert len(read_records(results)) == n + 1


def test_records_carry_the_group_measurement(tmp_path: Path) -> None:
    # seed 7 is used by no other test, so concurrent test runs do not share switch checkpoints
    specs = [fast_spec(f"t1/xor/{v}", 7) for v in ("global", "inst-samp", "inst-pe")]
    assert len(runner.group_runs(specs)) == 1
    for jobs in (2, 1):
        results = tmp_path / f"jobs{jobs}.jsonl"
        assert execute(specs, jobs, 2, 1, results) == []
        recs = read_records(results)
        assert len(recs) == 3 and all(r["group_seconds"] > 0 for r in recs)
        assert len({(r["group_seconds"], r["group_max_rss_mb"]) for r in recs}) == 1  # one group
        if jobs == 2:  # a fresh process per group: the peak RSS is the group's own
            assert recs[0]["group_max_rss_mb"] > 0
        else:  # the main process: its peak includes everything before, so it is not recorded
            assert recs[0]["group_max_rss_mb"] is None


def test_legacy_record_without_measurement_counts_as_done(tmp_path: Path) -> None:
    results = tmp_path / "r.jsonl"
    spec = fast_spec("t1/xor/inst-samp", 0)
    legacy = {  # written before the group_seconds and group_max_rss_mb fields existed
        "cell_id": spec.cell.cell_id,
        "dataset": spec.cell.dataset,
        "hp_hash": spec.hp_hash,
        "seed": 0,
        "threads": 2,
        "k": None,
        "value": 0.25,
        "g_checkpoint": G_CHECKPOINTS["xor"],
        "timestamp": "2026-11-15T10:00:00",
    }
    append_records([legacy], results)
    (record,) = read_records(results)
    assert run_key(record) == run_key({**record, "group_seconds": 1.0, "group_max_rss_mb": 900.0})
    calls: list[list[RunSpec]] = []

    def worker(specs: list[RunSpec], threads: int, commit: str) -> GroupResult:
        calls.append(specs)
        return GroupResult()

    assert execute([spec], 1, 2, 1, results, worker=worker) == []
    assert calls == []


def test_runner_matches_bif_reference(tmp_path: Path) -> None:
    results = tmp_path / "r.jsonl"
    cell = MATRIX["t1/xor/inst-samp"]
    execute([RunSpec(cell, base_hparams(cell), 0)], 1, 2, 1, results)
    (record,) = read_records(results)
    assert record["threads"] == 2
    assert record["g_checkpoint"] == "xor_nn_LR_model0_epochs_500_acc_0.97.npy"
    check_reference("xor_seed0_mcc", record["value"], threads=2)


def test_dirichlet_summary_for_global(tmp_path: Path) -> None:
    results = tmp_path / "r.jsonl"
    execute([fast_spec("t1/xor/global", 0)], 1, 2, 1, results)
    (record,) = read_records(results)
    d = record["dirichlet"]
    assert sum(d["mean"]) == pytest.approx(1.0)
    assert d["sum_std"] > 0
    assert "leak" not in record  # the leak is for instance-wise switches only


def test_local_table1_records_carry_the_label_leak(tmp_path: Path) -> None:
    # seed 12 is used by no other test, so concurrent test runs do not share switch checkpoints
    samp = fast_spec("t1/xor/inst-samp", 12)
    pe = fast_spec("t1/syn4/inst-pe", 12)
    val = RunSpec(pe.cell, {**pe.hparams, "split": "val"}, 12)
    assert runner.group_runs([pe, val]) == [[pe, val]]  # both write the same switch checkpoint
    results = tmp_path / "r.jsonl"
    assert execute([samp, val], 1, 2, 1, results) == []
    recs = {r["cell_id"]: r for r in read_records(results)}
    xor, syn4 = recs[samp.cell.cell_id], recs[val.cell.cell_id]
    assert xor["leak_truth"] == 0.0  # Syn1: the same true features for every instance
    assert 0.0 <= xor["leak"] <= 4.0  # at most 2k, k = 2
    assert syn4["hparams"]["split"] == "val" and syn4["value"] is not None
    assert syn4["leak"] >= 0.0
    assert syn4["leak_truth"] > 0.0  # Syn4: the true features and the class balance follow x11
    assert run_key(xor) == (samp.cell.cell_id, samp.hp_hash, 12, 2)

    # the leak changes no metric: the same run through run_multi_k gives the same value
    args = build_args({**samp.hparams, "dataset": "xor", "seed": 12})
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        assert run_multi_k(args, [args.ktop_real]) == {args.ktop_real: xor["value"]}
    finally:
        torch.set_num_threads(torch_threads)


def test_sampling_without_kl_with_zero_phi_is_recorded_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """phi of a feature is exactly 0 (no KL keeps it positive): no Gamma error or assert.

    The gradient of the Gamma draw at phi = 0 is infinite, so the importance network turns NaN
    after the first step and the switches on the test set are NaN: a failed run. The point
    estimate of the same group (S = 0 for that feature) runs on after it.
    """
    init = Model_switchlearning.__init__

    def init_with_zero_phi(self: Model_switchlearning, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        with torch.no_grad():  # softplus(-1e4) underflows: phi of feature 0 is exactly 0
            self.phi_fc3.weight[0].zero_()
            self.phi_fc3.bias[0] = -1e4

    monkeypatch.setattr(Model_switchlearning, "__init__", init_with_zero_phi)
    # seed 11 is used by no other test, so concurrent test runs do not share switch checkpoints
    pe = fast_spec("t1/xor/inst-pe", 11)  # kl_term 0
    samp = RunSpec(MATRIX["t1/xor/inst-samp"], {**pe.hparams, "point_estimate": 0}, 11)
    assert runner.group_runs([samp, pe]) == [[samp, pe]]  # pe runs after the failed run
    results = tmp_path / "r.jsonl"
    assert execute([samp, pe], 1, 2, 1, results) == []  # a failed run is a result, not an error
    recs = {r["cell_id"]: r for r in read_records(results)}
    failed, ok = recs[samp.cell.cell_id], recs[pe.cell.cell_id]
    assert failed["value"] is None and failed["failure"] == "nonfinite_switches"
    assert "22000 non-finite values" in failed["failure_detail"]  # all of S (2000 x 11) is NaN
    assert "leak" not in failed
    assert ok["value"] is not None and "failure" not in ok and "leak" in ok


def test_parallel_equals_sequential_and_isolates_errors(tmp_path: Path) -> None:
    ids = [
        f"t1/{ds}/{v}" for ds in ("xor", "orange_skin") for v in ("global", "inst-samp", "inst-pe")
    ]
    specs = [fast_spec(i, s) for i in ids for s in (0, 1)]
    seq, par = tmp_path / "seq.jsonl", tmp_path / "par.jsonl"
    assert execute(specs, 1, 2, 1, seq) == []
    # a global syn4 run exits inside bif.run; it must not stop the others
    bad = RunSpec(
        Cell("t1/syn4/global", "table1", "syn4", "global", "mcc"),
        fast_spec("t1/xor/global", 0).hparams,
        0,
    )
    errors = execute([*specs, bad], 4, 2, 1, par)
    assert len(errors) == 1 and "t1/syn4/global" in errors[0]

    def values(path: Path) -> dict[tuple[str, int], float]:
        return {(r["cell_id"], r["seed"]): r["value"] for r in read_records(path)}

    assert values(seq) == values(par)
    assert len(values(par)) == len(specs)


def test_tune_only_roznica_cells(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With a fake evaluator: only ROZNICA cells are tuned and the best config runs on all seeds."""
    results = tmp_path / "r.jsonl"
    good, bad = MATRIX["t1/orange_skin/inst-samp"], MATRIX["t1/xor/inst-samp"]
    seeds = [0, 1]

    def fake_value(spec: RunSpec) -> float:
        if spec.cell is good:
            return 1.0
        # xor: base config is far from the paper (ROZNICA); lr=0.05, alpha=1, epochs=10 is best
        hp = spec.hparams
        lr_ok, alpha_ok, epochs_ok = hp["lr"] == 0.05, hp["alpha"] == 1, hp["epochs"] == 10
        return float(0.5 + 0.1 * lr_ok + 0.2 * alpha_ok + 0.15 * epochs_ok)

    budgets: list[float | None] = []

    def fake_execute(specs: list[RunSpec], *args: Any, **kwargs: Any) -> list[str]:
        budgets.append(kwargs.get("mem_budget_gb"))
        done = {(r["cell_id"], r["hp_hash"], r["seed"]) for r in read_records(results)}
        recs = [
            {
                "cell_id": s.cell.cell_id,
                "k": None,
                "seed": s.seed,
                "value": fake_value(s),
                "hparams": s.hparams,
                "hp_hash": s.hp_hash,
                "hp_source": s.hp_source,
                "g_checkpoint": G_CHECKPOINTS.get(s.cell.dataset),
                "threads": 2,
            }
            for s in specs
            if (s.cell.cell_id, s.hp_hash, s.seed) not in done
        ]
        append_records(recs, results)
        return []

    monkeypatch.setattr(cli, "execute", fake_execute)
    a = argparse.Namespace(
        threads_per_job=2, mnist_jobs=1, results=results, force=False, mem_budget=12.5
    )
    cli.run_base([good, bad], seeds, a, 1)
    cli.run_tune([good, bad], seeds, a, 1)

    records = read_records(results)
    grid_cells = {r["cell_id"] for r in records if r["hp_source"] == "grid"}
    assert grid_cells == {bad.cell_id}
    winner = pick_winner(bad, records, 2)
    assert winner is not None
    assert (winner["lr"], winner["alpha"], winner["epochs"]) == (0.05, 1, 10)
    winner_seeds = {r["seed"] for r in records if r["hp_hash"] == hp_hash(winner)}
    assert winner_seeds == set(seeds)
    assert len(grid_hparams(bad)) == 18
    assert budgets == [12.5, 12.5, 12.5]  # base runs, the grid and the winner on all seeds


def crash_once_group(specs: list[RunSpec], threads: int, commit: str) -> GroupResult:
    """Kills its process the first time it runs (marker file), then returns fake records."""
    marker = Path(os.environ["BIF_TEST_CRASH_MARKER"])
    if not marker.exists():
        marker.touch()
        os._exit(1)
    return GroupResult(
        records=[
            {
                "cell_id": s.cell.cell_id,
                "hp_hash": s.hp_hash,
                "seed": s.seed,
                "threads": threads,
                "value": 0.5,
                "g_checkpoint": G_CHECKPOINTS.get(s.cell.dataset),
            }
            for s in specs
        ]
    )


def test_dead_worker_groups_are_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIF_TEST_CRASH_MARKER", str(tmp_path / "crashed"))
    results = tmp_path / "r.jsonl"
    specs = [fast_spec(f"t1/{ds}/inst-samp", 0) for ds in ("xor", "orange_skin", "syn4", "syn5")]
    errors = execute(specs, 2, 2, 1, results, worker=crash_once_group)
    assert errors == []
    assert (tmp_path / "crashed").exists()
    assert {r["cell_id"] for r in read_records(results)} == {s.cell.cell_id for s in specs}


def test_non_finite_run_is_recorded_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def nan_run(args: Any, ks: list[int]) -> dict[int, float]:
        calls.append(args.dataset)
        raise NonFiniteSwitchesError(f"{args.dataset}: switches S contain NaN")

    monkeypatch.setattr(runner, "run_multi_k", nan_run)
    results = tmp_path / "r.jsonl"
    spec = fast_spec("t2/credit/local-paper-b1", 2)
    assert execute([spec], 1, 2, 1, results) == []  # a failed run is a result, not an error
    recs = read_records(results)
    assert [r["k"] for r in recs] == [1, 3, 5]
    assert all(r["value"] is None and r["failure"] == "nonfinite_switches" for r in recs)
    assert all("contain NaN" in r["failure_detail"] and r["seed"] == 2 for r in recs)
    assert all(r["g_checkpoint"] == G_CHECKPOINTS["credit"] for r in recs)
    assert all(r["group_seconds"] > 0 and r["group_max_rss_mb"] is None for r in recs)

    execute([spec], 1, 2, 1, results)
    assert len(calls) == 1  # resume skips the failed run
    execute([spec], 1, 2, 1, results, force=True)
    assert len(calls) == 2


def _result(cell: Cell, hp: dict[str, Any], seed: int, value: float | None) -> dict[str, Any]:
    return {
        "cell_id": cell.cell_id,
        "k": None,
        "seed": seed,
        "value": value,
        "hp_hash": hp_hash(hp),
        "threads": 2,
        "timestamp": "2026-11-15T10:00:00",
    }


def test_nieudane_cell_is_tuned() -> None:
    cell = MATRIX["t1/syn6/inst-pe"]
    base = base_hparams(cell)
    # seed 1 failed; seed 0 alone would be ZGODNE (paper 0.856 +- 0.186)
    recs = [_result(cell, base, 0, 0.85), _result(cell, base, 1, None)]
    assert needs_tuning(load_reference(), cell, recs, [0, 1], 2)
    assert not needs_tuning(load_reference(), cell, recs[:1], [0], 2)


def test_grid_winner_skips_failed_configurations() -> None:
    cell = MATRIX["t1/syn4/inst-pe"]
    grid = grid_hparams(cell)
    values: list[float | None] = [None, None] + [0.1 * (i % 7) for i in range(len(grid) - 2)]
    recs = [_result(cell, hp, 0, v) for hp, v in zip(grid, values, strict=True)]
    winner, reason = grid_winner(cell, recs, 2)
    assert reason == "ok"
    assert winner == grid[2 + values[2:].index(max(v for v in values if v is not None))]

    all_failed = [_result(cell, hp, 0, None) for hp in grid]
    assert grid_winner(cell, all_failed, 2) == (None, "all_failed")
    assert grid_winner(cell, recs[:-1], 2) == (None, "incomplete")
    assert pick_winner(cell, all_failed, 2) is None


def test_records_of_another_model_g_are_stale(tmp_path: Path) -> None:
    results = tmp_path / "r.jsonl"
    orange, xor = fast_spec("t1/orange_skin/inst-pe", 0), fast_spec("t1/xor/inst-pe", 0)
    legacy = [  # written before the g_checkpoint field existed
        {
            "cell_id": s.cell.cell_id,
            "dataset": s.cell.dataset,
            "hp_hash": s.hp_hash,
            "seed": 0,
            "threads": 2,
            "k": None,
            "value": 0.1,
            "timestamp": "2026-11-14T10:00:00",
        }
        for s in (orange, xor)
    ]
    mnist = {
        "cell_id": "t4/mnist/local",
        "dataset": "mnist",
        "hp_hash": "h",
        "seed": 0,
        "threads": 2,
        "k": 1,
        "value": 0.8,
        "g_checkpoint": None,
    }
    append_records([*legacy, mnist], results)
    # orange_skin without the field used ..._acc_1.00.npy (stale); xor used today's file
    assert {r["cell_id"] for r in read_records(results)} == {"t1/xor/inst-pe", "t4/mnist/local"}
    assert len(read_records(results, current_only=False)) == 3
    assert execute([orange, xor], 1, 2, 1, results) == []  # only orange_skin is recomputed
    current = read_records(results)
    orange_recs = [r for r in current if r["cell_id"] == orange.cell.cell_id]
    assert len(orange_recs) == 1
    assert orange_recs[0]["g_checkpoint"] == "orange_skin_nn_LR_model0_epochs_500_acc_0.96.npy"
    assert [r["value"] for r in current if r["cell_id"] == xor.cell.cell_id] == [0.1]


def test_oracle_option_writes_file_next_to_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = tmp_path / "out" / "r.jsonl"
    report = tmp_path / "report.md"
    calls: list[tuple[list[str], list[int], int]] = []

    def fake_compute(
        datasets: list[str], ks: list[int], threads: int, commit: str
    ) -> dict[str, Any]:
        calls.append((datasets, ks, threads))
        entry = {
            "dataset": "credit",
            "k": 1,
            "bound": 0.9445,
            "best_features": [13],
            "g_checkpoint": G_CHECKPOINTS["credit"],
            "threads": threads,
        }
        return {"protocol": "test", "entries": [entry]}

    monkeypatch.setattr(cli, "compute_oracle", fake_compute)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bif-reproduce",
            "--oracle",
            "--report",
            "--results",
            str(results),
            "--report-path",
            str(report),
        ],
    )
    cli.main()
    assert calls == [(["adult_short", "credit"], [1, 3, 5], 2)]
    assert json.loads((results.parent / "oracle.json").read_text())["entries"][0]["bound"] == 0.9445
    assert "| Credit | 1 | 0.945 | 13 |" in report.read_text()
    assert not results.exists()  # --oracle/--report alone run no cells
