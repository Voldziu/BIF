import random
from pathlib import Path
from typing import Any

from bif.importance_network.report import REPORT_FILE, render, write_report
from bif.mnist.importance_networks import CANDIDATES, cost
from bif.paths import ROOT
from bif.reproduce.store import hp_hash

KS = (1, 2, 3, 4, 5)
LRS = (1e-3, 3e-3, 1e-2)
BY_MULT_ADDS = (
    "global",
    "mlp-3",
    "cnn-local-half",
    "cnn-local",
    "mlp-10",
    "mlp-30",
    "cnn-neigh-half",
    "cnn-wide-half",
    "mlp-100",
    "cnn-neigh",
    "mlp-300",
    "cnn-wide",
    "mlp-paper",
)
PASSING = {"mlp-paper": 0.95, "mlp-30": 0.95, "cnn-neigh": 0.952}


def rec(
    candidate: str, lr: float, stage: str, seed: int, k: int, value: float, leak: float = 0.5
) -> dict[str, Any]:
    c = cost(candidate)
    return {
        "candidate": candidate,
        "lr": lr,
        "stage": stage,
        "seed": seed,
        "k": k,
        "value": value,
        "params": c.params,
        "mult_adds": c.mult_adds,
        "train_seconds": 3.0 + seed,
        "epoch_losses": [0.5, 0.4],
        "leak": None if stage == "val" else leak,
        "threads": 2,
        "env": "test-env",
        "git_commit": "abc1234",
        "timestamp": f"2026-01-0{seed + 1}T00:00:00",
        "cell_id": f"importance-network/{stage}/{candidate}",
        "hp_hash": hp_hash({"lr": lr}),
    }


def complete(leak: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """Both stages for all 13 candidates (lr 3e-3 wins every grid) and the paper row."""
    leak = leak or {}
    out = []
    for c in CANDIDATES:
        for lr in LRS:
            for s in (0, 1):
                for k in KS:
                    out.append(rec(c, lr, "val", s, k, 0.9 if lr == 3e-3 else 0.8))
        base = PASSING.get(c, 0.7)
        for s in range(5):
            for k in KS:
                value = base + (s - 2) * 0.001
                out.append(rec(c, 3e-3, "test", s, k, value, leak.get(c, 0.5)))
    for s in range(5):
        for k in KS:
            out.append(rec("mlp-paper", 3e-3, "paper", s, k, 0.94))
    return out


def row(text: str, candidate: str) -> list[str]:
    line = next(x for x in text.splitlines() if x.startswith(f"| `{candidate}` |"))
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_report_file_lives_in_docs() -> None:
    assert REPORT_FILE == ROOT / "docs" / "importance-network" / "mnist-architecture.md"


def test_complete_results_sorted_by_mult_adds_with_paper_row_reference_and_winner() -> None:
    text = render(complete(), figure="mnist-architecture.png")
    positions = [text.index(f"| `{c}` |") for c in BY_MULT_ADDS]
    assert positions == sorted(positions)
    assert row(text, "cnn-neigh")[1:3] == ["2 161", "157 584"]
    assert row(text, "mlp-30")[3] == "0.003"
    assert "0.950 ± 0.002" in row(text, "mlp-30")
    assert "Wiersz papera" in text and "0.940 ± 0.000" in text
    assert "Referencja" in text
    assert "Zwycięzca: **`mlp-30`**" in text
    assert "![" in text and "mnist-architecture.png" in text


def test_candidate_without_results_has_status_brak() -> None:
    records = [r for r in complete() if r["candidate"] != "cnn-neigh"]
    text = render(records)
    cells = row(text, "cnn-neigh")
    assert "**BRAK**" in cells
    assert "Zwycięzca: **`mlp-30`**" in text


def test_incomplete_seeds_give_brak() -> None:
    records = [r for r in complete() if not (r["candidate"] == "mlp-30" and r["seed"] == 4)]
    text = render(records)
    assert "**BRAK**" in row(text, "mlp-30")
    assert "Zwycięzca: **`cnn-neigh`**" in text


def test_no_winner_is_stated() -> None:
    records = [r for r in complete() if r["candidate"] not in ("mlp-30", "cnn-neigh")]
    text = render(records)
    assert "Zwycięzcy nie ma" in text
    assert "Zwycięzca:" not in text


def test_high_leak_changes_neither_status_nor_winner() -> None:
    low = render(complete())
    high = render(complete(leak={"mlp-30": 9.0}))
    assert row(high, "mlp-30")[:-2] == row(low, "mlp-30")[:-2]
    assert "9.00" in row(high, "mlp-30")[-2]
    assert "Zwycięzca: **`mlp-30`**" in high


def test_render_deterministic_and_independent_of_record_order() -> None:
    records = complete()
    shuffled = list(records)
    random.Random(0).shuffle(shuffled)
    assert render(records) == render(records) == render(shuffled)
    assert "2026-01" not in render(records)


def test_write_report_writes_markdown_and_figure_deterministically(tmp_path: Path) -> None:
    records = complete()
    path = tmp_path / "out" / "report.md"
    write_report(records, path)
    figure = path.with_suffix(".png")
    first = (path.read_text(), figure.read_bytes())
    assert figure.name in first[0]
    write_report(records, path)
    assert (path.read_text(), figure.read_bytes()) == first


def test_write_report_without_results(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    write_report([], path)
    text = path.read_text()
    rows = [x for x in text.splitlines() if x.startswith("| `")]
    assert len(rows) == len(CANDIDATES)
    assert all("**BRAK**" in x for x in rows)
    assert "Zwycięzcy nie ma" in text
