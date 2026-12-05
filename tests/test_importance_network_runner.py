"""Records, grouping and resume of the importance-network runner, with training stubbed out."""

import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from bif.importance_network import runner
from bif.importance_network.core import KS, CandidateResult, SharedG
from bif.importance_network.runner import GroupResult, Record, Sink, Training
from bif.importance_network.specs import PAPER_LR, RunSpec
from bif.mnist.importance_networks import CANDIDATES, cost
from bif.reproduce.store import done_keys, hp_hash, read_records, run_key

CONTRACT = {
    "candidate",
    "lr",
    "stage",
    "seed",
    "k",
    "value",
    "params",
    "mult_adds",
    "train_seconds",
    "epoch_losses",
    "leak",
    "threads",
    "env",
    "git_commit",
    "timestamp",
    "cell_id",
    "hp_hash",
}


def _accuracy(name: str, lr: float, seed: int, k: int) -> float:
    """Deterministic fake accuracy: lr 3e-3 wins the grid for every candidate."""
    return 0.9 + 0.01 * k - abs(lr - 3e-3) - 0.001 * seed - 0.0001 * CANDIDATES.index(name)


class Stub:
    """Replaces the training of the runner; counts what would have been trained."""

    def __init__(self, fail: set[tuple[str, float]] | None = None, stop_after: int | None = None):
        self.g: list[tuple[int, bool]] = []
        self.candidates: list[tuple[str, float, int, bool]] = []
        self.paper: list[int] = []
        self.fail = fail or set()
        self.stop_after = stop_after

    def train_shared_g(self, seed: int, validation: bool, **kwargs: Any) -> SharedG:
        self.g.append((seed, validation))
        return SharedG(
            seed=seed,
            validation=validation,
            classifier=torch.nn.Identity(),
            train_loader=None,  # type: ignore[arg-type]
            eval_loader=None,  # type: ignore[arg-type]
            switch_epochs=kwargs.get("switch_epochs", 10),
            test_batch_size=1000,
            label_a=3,
            label_b=8,
        )

    def run_candidate(self, shared: SharedG, name: str, lr: float) -> CandidateResult:
        if self.stop_after is not None and len(self.candidates) >= self.stop_after:
            raise KeyboardInterrupt
        if (name, lr) in self.fail:
            raise AssertionError("a run that fails")
        self.candidates.append((name, lr, shared.seed, shared.validation))
        return CandidateResult(
            accuracies={k: _accuracy(name, lr, shared.seed, k) for k in KS},
            leak={k: 0.1 * k for k in KS},
            train_seconds=1.5,
            epoch_losses=[3.0, 2.0],
        )

    def run_paper_row(self, seed: int) -> dict[int, float]:
        self.paper.append(seed)
        return {k: 0.8 + 0.01 * k for k in KS}


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> Stub:
    s = Stub()
    monkeypatch.setattr(runner, "train_shared_g", s.train_shared_g)
    monkeypatch.setattr(runner, "run_candidate", s.run_candidate)
    monkeypatch.setattr(runner, "run_paper_row", s.run_paper_row)
    monkeypatch.setattr(runner, "git_commit", lambda: "abc1234")
    return s


def _run(results: Path, candidates: list[str], **kwargs: Any) -> list[str]:
    opts: dict[str, Any] = {"test_seeds": [0, 1], "jobs": 1, "threads": 2, "force": False}
    opts.update(kwargs)
    return runner.run_experiment(candidates, results=results, **opts)


def test_record_has_every_field_of_the_contract() -> None:
    spec = RunSpec("cnn-neigh", 1e-2, "test", 3)
    result = CandidateResult(
        accuracies=dict.fromkeys(KS, 0.9),
        leak=dict.fromkeys(KS, 0.5),
        train_seconds=2.0,
        epoch_losses=[1.0],
    )
    records = runner.candidate_records(spec, result, 2, "abc1234", Training())
    assert [r["k"] for r in records] == list(KS)
    r = records[0]
    assert set(r) >= CONTRACT
    assert r["cell_id"] == "importance-network/test/cnn-neigh"
    assert r["hp_hash"] == hp_hash({"lr": 1e-2})
    assert (r["params"], r["mult_adds"]) == (cost("cnn-neigh").params, cost("cnn-neigh").mult_adds)
    assert (r["candidate"], r["lr"], r["stage"], r["seed"], r["threads"]) == (
        "cnn-neigh",
        1e-2,
        "test",
        3,
        2,
    )
    assert r["epoch_losses"] == [1.0] and r["leak"] == 0.5 and r["train_seconds"] == 2.0
    assert run_key(r) == ("importance-network/test/cnn-neigh", hp_hash({"lr": 1e-2}), 3, 2)
    json.dumps(records)  # serialisable as the results file needs


def test_paper_records_have_every_field() -> None:
    spec = RunSpec("mlp-paper", PAPER_LR, "paper", 0)
    records = runner.paper_records(spec, dict.fromkeys(KS, 0.8), 30.0, 2, "abc1234")
    assert all(set(r) >= CONTRACT for r in records)
    assert records[0]["cell_id"] == "importance-network/paper/mlp-paper"
    assert records[0]["leak"] is None and records[0]["epoch_losses"] == []


def test_groups_follow_stage_and_seed() -> None:
    specs = [
        RunSpec("mlp-3", 1e-3, "val", 0),
        RunSpec("global", 1e-3, "val", 1),
        RunSpec("global", 1e-3, "val", 0),
        RunSpec("mlp-3", 1e-3, "test", 0),
        RunSpec("mlp-paper", PAPER_LR, "paper", 0),
    ]
    groups = runner.group_specs(specs)
    assert sorted([(g[0].stage, g[0].seed, len(g)) for g in groups]) == [
        ("paper", 0, 1),
        ("test", 0, 1),
        ("val", 0, 2),
        ("val", 1, 1),
    ]


def test_one_g_per_stage_and_seed(stub: Stub, tmp_path: Path) -> None:
    assert _run(tmp_path / "r.jsonl", ["mlp-3", "global"]) == []
    # stage 1: seeds 0, 1 on the split; stage 2: test seeds 0, 1 on the full training part
    assert sorted(stub.g) == [(0, False), (0, True), (1, False), (1, True)]
    assert len(stub.candidates) == 2 * 3 * 2 + 2 * 2
    assert stub.paper == [0, 1]


def test_resume_after_interruption(
    stub: Stub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    results = tmp_path / "r.jsonl"
    stub.stop_after = 4
    with pytest.raises(KeyboardInterrupt):
        _run(results, ["mlp-3", "global"])
    stored = results.read_text()
    assert len(stored.splitlines()) == 4 * len(KS)  # every finished run is stored, whole

    stub.stop_after = None
    stub.candidates.clear()
    assert _run(results, ["mlp-3", "global"]) == []
    assert results.read_text().startswith(stored)  # stored records untouched
    assert len(stub.candidates) == 2 * 3 * 2 - 4 + 2 * 2  # only the missing runs
    complete = results.read_text()

    stub.candidates.clear()
    stub.paper.clear()
    assert _run(results, ["mlp-3", "global"]) == []
    assert stub.candidates == [] and stub.paper == []
    assert results.read_text() == complete

    assert _run(results, ["mlp-3", "global"], force=True) == []
    assert len(stub.candidates) == 2 * 3 * 2 + 2 * 2
    assert stub.paper == [0, 1]
    assert results.read_text().startswith(complete)


def test_records_in_file_match_contract(stub: Stub, tmp_path: Path) -> None:
    results = tmp_path / "r.jsonl"
    _run(results, ["mlp-3"], stages=("val",))
    records = read_records(results)
    assert len(records) == 2 * 3 * len(KS)
    assert all(set(r) >= CONTRACT for r in records)
    assert len(done_keys(results)) == 2 * 3


def test_incomplete_grid_skips_stage2_with_warning(
    stub: Stub, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stub.fail = {("mlp-3", 1e-2)}
    errors = _run(tmp_path / "r.jsonl", ["mlp-3", "global"])
    assert len(errors) == 2  # mlp-3 at lr 1e-2 on both validation seeds
    stage2 = [c for c in stub.candidates if not c[3]]
    assert {c[0] for c in stage2} == {"global"}
    assert all(c[1] == 3e-3 for c in stage2)  # the grid winner of the stub


def test_full_set_wires_78_65_5(stub: Stub, tmp_path: Path) -> None:
    errors = runner.run_experiment(
        list(CANDIDATES), results=tmp_path / "r.jsonl", jobs=1, threads=2, force=False
    )
    assert errors == []
    val = [c for c in stub.candidates if c[3]]
    test = [c for c in stub.candidates if not c[3]]
    assert (len(val), len(test), len(stub.paper)) == (78, 65, 5)
    assert len(stub.g) == 2 + 5  # one g per (stage, seed)


def test_threads_restored_after_in_process_run(stub: Stub, tmp_path: Path) -> None:
    before = torch.get_num_threads()
    _run(tmp_path / "r.jsonl", ["global"], stages=("val",), threads=1)
    assert torch.get_num_threads() == before
    assert {r["threads"] for r in read_records(tmp_path / "r.jsonl")} == {1}


def _fake_records(s: RunSpec, threads: int, commit: str, training: Training) -> list[Record]:
    result = CandidateResult(
        accuracies={k: _accuracy(s.candidate, s.lr, s.seed, k) for k in KS},
        leak=dict.fromkeys(KS, 0.0),
        train_seconds=0.1,
        epoch_losses=[1.0],
    )
    return runner.candidate_records(s, result, threads, commit, training)


def fake_worker(
    specs: list[RunSpec], threads: int, commit: str, training: Training, on_run: Sink
) -> GroupResult:
    """Module level, so a spawned worker process can import it."""
    res = GroupResult()
    for s in specs:
        records = _fake_records(s, threads, commit, training)
        on_run(records)
        res.runs.append(records)
    return res


def killed_worker(
    specs: list[RunSpec], threads: int, commit: str, training: Training, on_run: Sink
) -> GroupResult:
    """Finishes the first run of its group, then its process dies as if killed."""
    on_run(_fake_records(specs[0], threads, commit, training))
    os._exit(1)


def test_pool_appends_every_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "prefetch_mnist", lambda: None)
    results = tmp_path / "r.jsonl"
    specs = [
        RunSpec(c, lr, "val", s) for s in (0, 1) for c in ("mlp-3", "global") for lr in (1e-3,)
    ]
    assert runner.execute(specs, 2, 2, results, worker=fake_worker) == []
    assert len(done_keys(results)) == 4
    # a rerun finds everything done and starts no process
    assert runner.execute(specs, 2, 2, results, worker=fake_worker) == []
    assert len(read_records(results)) == 4 * len(KS)


def test_pool_resume_after_interruption_inside_a_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "prefetch_mnist", lambda: None)
    results = tmp_path / "r.jsonl"
    specs = [RunSpec("mlp-3", lr, "val", 0) for lr in (1e-3, 3e-3, 1e-2)]  # one group
    errors = runner.execute(specs, 2, 2, results, worker=killed_worker)
    assert len(errors) == 2  # the two runs the dead process never finished
    stored = results.read_text()
    assert len(read_records(results)) == len(KS)  # the finished run is stored, whole
    assert {r["lr"] for r in read_records(results)} == {1e-3}

    assert runner.execute(specs, 2, 2, results, worker=fake_worker) == []
    assert results.read_text().startswith(stored)  # stored records untouched
    assert len(read_records(results)) == 3 * len(KS)  # only the two missing runs were added
    assert len(done_keys(results)) == 3
