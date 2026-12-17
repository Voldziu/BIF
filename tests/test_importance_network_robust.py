"""Robust evaluation runs (`bif.importance_network.robust`) and the `--robust` mode of the CLI."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from bif.importance_network import cli, robust
from bif.importance_network.core import (
    KS,
    SharedG,
    TrainedCandidate,
    run_candidate,
    train_candidate,
    train_shared_g,
)
from bif.importance_network.measures import N_PIXELS, EvaluatorClassifier, pixel_mask
from bif.importance_network.robust import (
    FIELDS,
    RESERVED,
    Models,
    RobustSpec,
    cell_id,
    score_candidate,
    score_reserved,
    stage2_of,
)
from bif.importance_network.runner import Training
from bif.mnist.importance_networks import CANDIDATES
from bif.mnist.mnist_posthoc_accuracy_eval import BinarizedTestClassifier
from bif.reproduce.store import read_records
from bif.utils.env import env_fingerprint

SHORT = {"classifier_epochs": 1, "switch_epochs": 1}
LRS = (1e-3, 3e-3, 1e-2)


def _val_records(candidates: list[str], threads: int = 2) -> list[dict[str, Any]]:
    """A complete stage-1 grid in which lr 3e-3 wins for every candidate."""
    return [
        {
            "candidate": c,
            "lr": lr,
            "stage": "val",
            "seed": s,
            "k": k,
            "value": 0.9 - abs(lr - 3e-3),
            "threads": threads,
            "env": env_fingerprint(threads),
            "cell_id": f"importance-network/val/{c}",
            "hp_hash": "x",
        }
        for c in candidates
        for lr in LRS
        for s in (0, 1)
        for k in KS
    ]


def _write(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


# --- names -------------------------------------------------------------------------------------


def test_reserved_names_do_not_collide_with_candidates() -> None:
    assert len(CANDIDATES) == 13
    assert not set(RESERVED) & set(CANDIDATES)
    ids = [cell_id(n) for n in (*RESERVED, *CANDIDATES)]
    assert len(set(ids)) == len(ids)


# --- baselines on fake data: no global RNG use ---------------------------------------------------


class _Data:
    def __init__(self, n: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        keep = rng.random((n, 49)) < 0.3
        self.smp = (pixel_mask(keep) * rng.random((n, N_PIXELS))).astype(np.float32)
        self.tgt = (rng.random(n) > 0.5).astype(np.float32)


class _Loader:
    def __init__(self, data: _Data) -> None:
        self.dataset = data


class _G(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(N_PIXELS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.fc(x).flatten()
        return out


def _fake_shared(seed: int = 0) -> SharedG:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        g = _G()
    return SharedG(
        seed=seed,
        validation=False,
        classifier=g,
        train_loader=_Loader(_Data(400, 1)),  # type: ignore[arg-type]
        eval_loader=_Loader(_Data(300, 2)),  # type: ignore[arg-type]
        switch_epochs=1,
        test_batch_size=1000,
        label_a=3,
        label_b=8,
    )


@pytest.fixture(scope="module")
def models() -> Models:
    torch.manual_seed(0)
    return Models(EvaluatorClassifier().eval(), EvaluatorClassifier().eval(), _G().eval())


def test_baselines_leave_the_global_generators_alone(models: Models) -> None:
    shared = _fake_shared()
    np_before, pt_before = np.random.get_state()[1].copy(), torch.get_rng_state().clone()
    out = {name: score_reserved(shared, name, models) for name in RESERVED}
    assert np.array_equal(np.random.get_state()[1], np_before)
    assert torch.equal(torch.get_rng_state(), pt_before)
    again = {name: score_reserved(_fake_shared(), name, models) for name in RESERVED}
    assert out == again  # the seed alone decides the draws


def test_reserved_rows_carry_their_measures_only(models: Models) -> None:
    shared = _fake_shared()
    random, ink, coder = (score_reserved(shared, n, models) for n in RESERVED)
    assert all(random[k][f] is not None for k in KS for f in ("sufficiency", "conf_drop"))
    assert all(ink[k]["sufficiency"] is None and ink[k]["conf_drop"] is not None for k in KS)
    assert all(coder[k]["probe"] == 1.0 for k in KS)
    assert set(random[1]) == set(FIELDS)


# --- 3.1 the same networks as stage 2 ------------------------------------------------------------


@pytest.fixture(scope="module")
def shared_test() -> SharedG:
    return train_shared_g(0, False, **SHORT)


def test_same_patch_choice_as_the_architecture_experiment(shared_test: SharedG) -> None:
    expected = run_candidate(shared_test, "global", 3e-3).accuracies
    trained = train_candidate(shared_test, "global", 3e-3)
    posthoc = BinarizedTestClassifier(label_a=3, label_b=8).eval()
    torch.manual_seed(0)
    m = Models(EvaluatorClassifier().eval(), EvaluatorClassifier().eval(), posthoc)
    measures, accs = score_candidate(shared_test, trained, m)
    assert accs == expected
    assert {k: measures[k]["posthoc"] for k in KS} == expected
    assert all(set(measures[k]) == set(FIELDS) for k in KS)
    assert all(measures[k]["probe"] is not None for k in KS)


# --- runs, resume and stage-1 errors with training stubbed out -----------------------------------


class Stub:
    def __init__(self, stop_after: int | None = None) -> None:
        self.g: list[int] = []
        self.runs: list[tuple[str, int]] = []
        self.models = 0
        self.stop_after = stop_after

    def _count(self, name: str, seed: int) -> None:
        if self.stop_after is not None and len(self.runs) >= self.stop_after:
            raise KeyboardInterrupt
        self.runs.append((name, seed))

    def train_shared_g(self, seed: int, validation: bool, **kwargs: Any) -> SharedG:
        self.g.append(seed)
        return _fake_shared(seed)

    def train_candidate(self, shared: SharedG, name: str, lr: float) -> TrainedCandidate:
        self._count(name, shared.seed)
        return TrainedCandidate(nn.Identity(), np.zeros(1), np.zeros(1), np.zeros(1), 1.0, [1.0])

    def score_candidate(self, shared: SharedG, trained: Any, models: Any) -> Any:
        return {k: dict.fromkeys(FIELDS, 0.5) for k in KS}, dict.fromkeys(KS, 0.5)

    def score_reserved(self, shared: SharedG, name: str, models: Any) -> Any:
        self._count(name, shared.seed)
        return {k: dict.fromkeys(FIELDS, 0.4) for k in KS}

    def load_models(self, *args: Any) -> Any:
        self.models += 1
        return None


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> Stub:
    s = Stub()
    for name in ("train_shared_g", "train_candidate", "score_candidate", "score_reserved"):
        monkeypatch.setattr(robust, name, getattr(s, name))
    monkeypatch.setattr(robust, "load_models", s.load_models)
    monkeypatch.setattr(robust, "git_commit", lambda: "abc")
    return s


def test_resume_runs_only_what_is_missing(stub: Stub, tmp_path: Path) -> None:
    results = _write(tmp_path / "results.jsonl", _val_records(["global", "mlp-3"]))
    out = tmp_path / "robust.jsonl"
    kwargs: dict[str, Any] = {"seeds": [0, 1], "threads": 2, "results": results, "robust": out}

    stub.stop_after = 4  # interrupted in the middle of seed 0
    with pytest.raises(KeyboardInterrupt):
        robust.run_robust(["global", "mlp-3"], **kwargs)
    assert stub.runs == [("random", 0), ("random-ink", 0), ("label-coder", 0), ("global", 0)]
    assert len(read_records(out)) == 4 * len(KS)

    stub.stop_after, stub.runs = None, []
    assert robust.run_robust(["global", "mlp-3"], **kwargs) == []
    assert stub.runs == [("mlp-3", 0), *[(n, 1) for n in (*RESERVED, "global", "mlp-3")]]
    assert len(read_records(out)) == 10 * len(KS)

    stub.runs, stub.models = [], 0
    robust.run_robust(["global", "mlp-3"], **kwargs)
    assert stub.runs == [] and stub.models == 0  # nothing pending: no evaluator either

    robust.run_robust(["global", "mlp-3"], **kwargs, force=True)
    assert len(stub.runs) == 10


def test_records_carry_the_measures_and_the_run_key(stub: Stub, tmp_path: Path) -> None:
    results = _write(tmp_path / "results.jsonl", _val_records(["global"]))
    out = tmp_path / "robust.jsonl"
    robust.run_robust(["global"], seeds=[0], threads=2, results=results, robust=out)
    records = read_records(out)
    g = [r for r in records if r["candidate"] == "global"]
    assert [r["k"] for r in g] == list(KS)
    assert all(r["lr"] == 3e-3 and r["stage"] == "robust" for r in g)
    assert all(set(FIELDS) <= set(r) for r in records)
    assert {r["cell_id"] for r in records} == {cell_id(n) for n in (*RESERVED, "global")}
    assert all(r["mult_adds"] is None for r in records if r["candidate"] in RESERVED)


def test_missing_stage_1_is_an_error_and_trains_nothing(stub: Stub, tmp_path: Path) -> None:
    results = _write(tmp_path / "results.jsonl", _val_records(["mlp-3"])[:-1])  # incomplete grid
    out = tmp_path / "r.jsonl"
    errors = robust.run_robust(["mlp-3"], seeds=[0], threads=2, results=results, robust=out)
    assert len(errors) == 1 and "stage 1" in errors[0] and "mlp-3" in errors[0]
    assert ("mlp-3", 0) not in stub.runs  # the reserved rows still run; the candidate never
    assert not any(r["candidate"] == "mlp-3" for r in read_records(out))


# --- stage-2 comparison (decision 8) -------------------------------------------------------------


def _test_record(env: str, value: float) -> dict[str, Any]:
    return {"candidate": "global", "lr": 3e-3, "stage": "test", "seed": 0, "k": 1, "value": value,
            "threads": 2, "env": env}  # fmt: skip


def test_stage_2_is_compared_in_the_same_environment() -> None:
    stage2 = stage2_of([_test_record(env_fingerprint(2), 0.8)], 2)
    spec = RobustSpec("global", 0, 3e-3)
    assert stage2.mismatches(spec, dict.fromkeys(KS, 0.8)) == []
    assert len(stage2.mismatches(spec, dict.fromkeys(KS, 0.7))) == 1


def test_stage_2_is_not_compared_with_other_epochs() -> None:
    stage2 = stage2_of([_test_record(env_fingerprint(2), 0.8)], 2, Training(1, 1))
    assert stage2.mismatches(RobustSpec("global", 0, 3e-3), dict.fromkeys(KS, 0.1)) == []


def test_stage_2_is_not_compared_in_another_environment(caplog: pytest.LogCaptureFixture) -> None:
    stage2 = stage2_of([_test_record("elsewhere", 0.8)], 2)
    assert stage2.values is None
    assert stage2.mismatches(RobustSpec("global", 0, 3e-3), dict.fromkeys(KS, 0.1)) == []
    assert "not compared" in caplog.text


# --- CLI -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["--robust", "--stages", "val"],
        ["--robust", "--jobs", "2"],
        ["--robust", "--evaluator-epochs", "1"],  # smoke epochs into the default results file
        ["--evaluator-epochs", "1"],  # needs --robust
    ],
)
def test_cli_rejects(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(argv)


def test_cli_robust_runs_and_reports(stub: Stub, tmp_path: Path) -> None:
    results = _write(tmp_path / "results.jsonl", _val_records(["global"]))
    out, report = tmp_path / "robust.jsonl", tmp_path / "robust.md"
    cli.main(
        ["--robust", "--candidates", "global", "--seeds", "1", "--evaluator-epochs", "1",
         "--results", str(results), "--robust-results", str(out), "--report",
         "--report-path", str(report)]
    )  # fmt: skip
    assert len([r for r in read_records(out) if r["candidate"] == "global"]) == len(KS)
    assert "Odporna ocena" in report.read_text()
