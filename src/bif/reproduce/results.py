"""Aggregation of JSONL records into per-cell series, statuses and the tuning winner."""

import itertools
from typing import Any

from bif.reproduce.cells import Cell, base_hparams
from bif.reproduce.criterion import PaperValue, Status, mnist_ref, status, table1_ref, table2_ref
from bif.reproduce.store import hp_hash

GRID_LR = [0.001, 0.01, 0.05]
GRID_ALPHA = [0.01, 0.1, 1]
GRID_EPOCHS = [5, 10]

# k -> seed -> value
Series = dict[int | None, dict[int, float]]


def series(records: list[dict[str, Any]], cell_id: str, hash_: str, threads: int) -> Series:
    """Values by k and seed; a run recomputed with --force keeps its newest record."""
    out: Series = {}
    for r in sorted(records, key=lambda r: str(r.get("timestamp", ""))):
        if r["cell_id"] == cell_id and r["hp_hash"] == hash_ and r["threads"] == threads:
            out.setdefault(r["k"], {})[int(r["seed"])] = float(r["value"])
    return out


def paper_ref(ref_data: dict[str, Any], cell: Cell, k: int | None) -> PaperValue:
    if cell.table == "table1":
        return table1_ref(ref_data, cell.dataset, cell.variant)
    assert k is not None
    if cell.table == "table2":
        return table2_ref(ref_data, cell.dataset, cell.paper_mode, k)
    return mnist_ref(ref_data, k)


def series_status(
    ref_data: dict[str, Any], cell: Cell, s: Series, seeds: list[int]
) -> dict[int | None, Status]:
    """Status per k from the mean over `seeds` (BRAK when a seed is missing)."""
    out: dict[int | None, Status] = {}
    for k in cell.k_values:
        by_seed = s.get(k, {})
        values = [by_seed[x] for x in seeds if x in by_seed]
        mean = sum(values) / len(values) if len(values) == len(seeds) else None
        out[k] = status(mean, paper_ref(ref_data, cell, k), cell.metric)
    return out


def needs_tuning(
    ref_data: dict[str, Any],
    cell: Cell,
    records: list[dict[str, Any]],
    seeds: list[int],
    threads: int,
) -> bool:
    """A tabular cell is tuned when any of its k has status ROZNICA with base hyperparameters."""
    if not cell.tunable:
        return False
    s = series(records, cell.cell_id, hp_hash(base_hparams(cell)), threads)
    return "ROZNICA" in series_status(ref_data, cell, s, seeds).values()


def grid_hparams(cell: Cell) -> list[dict[str, Any]]:
    """lr x alpha x epochs around the base entry (batch, num_Dir_samples and switches kept)."""
    base = base_hparams(cell)
    return [
        {**base, "lr": lr, "alpha": alpha, "epochs": epochs}
        for lr, alpha, epochs in itertools.product(GRID_LR, GRID_ALPHA, GRID_EPOCHS)
    ]


def pick_winner(
    cell: Cell, records: list[dict[str, Any]], threads: int, tune_seed: int = 0
) -> dict[str, Any] | None:
    """Grid configuration with the best seed-`tune_seed` score (mean over k); first wins ties.

    `None` unless every grid configuration has a result: a winner of a partial grid would
    present an incomplete search as tuned.
    """
    best: tuple[float, dict[str, Any]] | None = None
    for hp in grid_hparams(cell):
        s = series(records, cell.cell_id, hp_hash(hp), threads)
        values = [s[k][tune_seed] for k in cell.k_values if tune_seed in s.get(k, {})]
        if len(values) != len(cell.k_values):
            return None
        score = sum(values) / len(values)
        if best is None or score > best[0]:
            best = (score, hp)
    return None if best is None else best[1]
