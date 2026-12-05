"""The bif-importance-network command: listing, selection, wiring of the stages, report."""

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from bif.importance_network import cli, runner
from bif.importance_network.core import KS
from bif.importance_network.runner import Training
from bif.mnist.importance_networks import CANDIDATES, cost
from bif.reproduce.store import append_records


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


@pytest.fixture
def log() -> Iterator[_Collect]:
    handler = _Collect()
    logger = logging.getLogger("bif.importance_network")
    logger.addHandler(handler)
    yield handler
    logger.removeHandler(handler)


@pytest.fixture
def no_training(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("trained a model")

    for name in ("train_shared_g", "run_candidate", "run_paper_row"):
        monkeypatch.setattr(runner, name, boom)


def test_list_prints_13_candidates_with_cost(no_training: None, log: _Collect) -> None:
    cli.main(["--list"])
    rows = [line for line in log.lines if line.split()[0] in CANDIDATES]
    assert [r.split()[0] for r in rows] == list(CANDIDATES)
    for row, name in zip(rows, CANDIDATES, strict=True):
        c = cost(name)
        assert f"{c.params:,}".replace(",", " ") in row
        assert f"{c.mult_adds:,}".replace(",", " ") in row


def test_unknown_candidate_lists_names(
    no_training: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--candidates", "mlp-3,nie-ma-takiej", "--results", "x.jsonl"])
    err = capsys.readouterr().err
    assert "nie-ma-takiej" in err and "cnn-local-half" in err


def test_candidate_selection() -> None:
    assert cli.parse_candidates("all") == list(CANDIDATES)
    assert cli.parse_candidates("global, mlp-3") == ["global", "mlp-3"]


def test_short_training_needs_own_results_file(no_training: None) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--switch-epochs", "1"])


def test_main_wires_full_set(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: dict[str, Any] = {}

    def fake(candidates: list[str], **kwargs: Any) -> list[str]:
        calls.update(kwargs, candidates=candidates)
        return []

    monkeypatch.setattr(runner, "run_experiment", fake)
    results = tmp_path / "r.jsonl"
    cli.main(["--results", str(results), "--jobs", "3", "--seeds", "2"])
    assert calls["candidates"] == list(CANDIDATES)
    assert calls["test_seeds"] == [0, 1]
    assert (calls["jobs"], calls["threads"], calls["force"]) == (3, 2, False)
    assert calls["results"] == results
    assert tuple(calls["stages"]) == ("val", "test", "paper")
    assert calls["training"] == Training()


def test_main_counts_78_65_5(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from test_importance_network_runner import Stub

    s = Stub()
    monkeypatch.setattr(runner, "train_shared_g", s.train_shared_g)
    monkeypatch.setattr(runner, "run_candidate", s.run_candidate)
    monkeypatch.setattr(runner, "run_paper_row", s.run_paper_row)
    monkeypatch.setattr(runner, "git_commit", lambda: "abc1234")
    cli.main(["--results", str(tmp_path / "r.jsonl"), "--jobs", "1"])
    val = [c for c in s.candidates if c[3]]
    test = [c for c in s.candidates if not c[3]]
    assert (len(val), len(test), len(s.paper)) == (78, 65, 5)


def test_failed_run_exits_nonzero(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runner, "run_experiment", lambda *a, **k: ["val mlp-3: boom"])
    with pytest.raises(SystemExit) as e:
        cli.main(["--results", str(tmp_path / "r.jsonl")])
    assert e.value.code == 1


def test_report_only_writes_report_and_runs_nothing(no_training: None, tmp_path: Path) -> None:
    from test_importance_network_runner import Stub

    results = tmp_path / "r.jsonl"
    s = Stub()
    spec_records = []
    from bif.importance_network.specs import RunSpec

    for seed in (0, 1):
        res = s.run_candidate(s.train_shared_g(seed, True), "global", 1e-3)
        spec_records += runner.candidate_records(
            RunSpec("global", 1e-3, "val", seed), res, 2, "abc", Training()
        )
    append_records(spec_records, results)
    report = tmp_path / "docs" / "report.md"
    cli.main(["--report", "--results", str(results), "--report-path", str(report)])
    text = report.read_text()
    assert "global" in text
    assert len(results.read_text().splitlines()) == 2 * len(KS)  # nothing appended
