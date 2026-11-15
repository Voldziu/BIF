"""Aggregation of JSONL records into per-cell series, statuses and the tuning winner."""

import itertools
from typing import Any

from bif.reproduce.cells import Cell, base_hparams
from bif.reproduce.criterion import PaperValue, Status, mnist_ref, status, table1_ref, table2_ref
from bif.reproduce.store import hp_hash

GRID_LR = [0.001, 0.01, 0.05]
GRID_ALPHA = [0.01, 0.1, 1]
GRID_EPOCHS = [5, 10]

# k -> seed -> value (successful runs only)
Series = dict[int | None, dict[int, float]]
# k -> seeds whose run failed (non-finite switches, record value null)
Failures = dict[int | None, set[int]]


def _latest(
    records: list[dict[str, Any]], cell_id: str, hash_: str, threads: int
) -> dict[int | None, dict[int, float | None]]:
    """Newest value by k and seed (None for a failed run); --force reruns replace older ones."""
    out: dict[int | None, dict[int, float | None]] = {}
    for r in sorted(records, key=lambda r: str(r.get("timestamp", ""))):
        if r["cell_id"] == cell_id and r["hp_hash"] == hash_ and r["threads"] == threads:
            value = r["value"]
            out.setdefault(r["k"], {})[int(r["seed"])] = None if value is None else float(value)
    return out


def series(records: list[dict[str, Any]], cell_id: str, hash_: str, threads: int) -> Series:
    """Values by k and seed of the successful runs; a run recomputed with --force keeps its newest record."""
    return {
        k: {seed: v for seed, v in by_seed.items() if v is not None}
        for k, by_seed in _latest(records, cell_id, hash_, threads).items()
    }


def failures(records: list[dict[str, Any]], cell_id: str, hash_: str, threads: int) -> Failures:
    """Seeds by k whose newest run failed (non-finite switches)."""
    out: Failures = {}
    for k, by_seed in _latest(records, cell_id, hash_, threads).items():
        failed = {seed for seed, v in by_seed.items() if v is None}
        if failed:
            out[k] = failed
    return out


def paper_ref(ref_data: dict[str, Any], cell: Cell, k: int | None) -> PaperValue:
    if cell.table == "table1":
        return table1_ref(ref_data, cell.dataset, cell.variant)
    assert k is not None
    if cell.table == "table2":
        return table2_ref(ref_data, cell.dataset, cell.paper_mode, k)
    return mnist_ref(ref_data, k)


def series_status(
    ref_data: dict[str, Any],
    cell: Cell,
    s: Series,
    seeds: list[int],
    failed: Failures | None = None,
) -> dict[int | None, Status]:
    """Status per k from the mean over `seeds`: NIEUDANE when a seed failed, BRAK when one is missing."""
    out: dict[int | None, Status] = {}
    for k in cell.k_values:
        if failed and failed.get(k, set()) & set(seeds):
            out[k] = "NIEUDANE"
            continue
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
    """A tabular cell is tuned when any of its k has status ROZNICA or NIEUDANE with base hyperparameters."""
    if not cell.tunable:
        return False
    h = hp_hash(base_hparams(cell))
    s = series(records, cell.cell_id, h, threads)
    statuses = series_status(ref_data, cell, s, seeds, failures(records, cell.cell_id, h, threads))
    return bool({"ROZNICA", "NIEUDANE"} & set(statuses.values()))


def grid_hparams(cell: Cell) -> list[dict[str, Any]]:
    """lr x alpha x epochs around the base entry (batch, num_Dir_samples and switches kept)."""
    base = base_hparams(cell)
    return [
        {**base, "lr": lr, "alpha": alpha, "epochs": epochs}
        for lr, alpha, epochs in itertools.product(GRID_LR, GRID_ALPHA, GRID_EPOCHS)
    ]


def grid_winner(
    cell: Cell, records: list[dict[str, Any]], threads: int, tune_seed: int = 0
) -> tuple[dict[str, Any] | None, str]:
    """Best grid configuration by its seed-`tune_seed` score (mean over k) and why it may be None.

    The reason is "ok", "incomplete" (a configuration has no result yet: a winner of a
    partial grid would present an incomplete search as tuned) or "all_failed". A
    configuration that failed on the tuning seed (non-finite switches) is complete but loses
    to every successful one; the first configuration wins ties.
    """
    best: tuple[float, dict[str, Any]] | None = None
    for hp in grid_hparams(cell):
        latest = _latest(records, cell.cell_id, hp_hash(hp), threads)
        if any(tune_seed not in latest.get(k, {}) for k in cell.k_values):
            return None, "incomplete"
        values = [latest[k][tune_seed] for k in cell.k_values]
        if any(v is None for v in values):
            continue
        score = sum(v for v in values if v is not None) / len(values)
        if best is None or score > best[0]:
            best = (score, hp)
    if best is None:
        return None, "all_failed"
    return best[1], "ok"


def pick_winner(
    cell: Cell, records: list[dict[str, Any]], threads: int, tune_seed: int = 0
) -> dict[str, Any] | None:
    """Grid configuration with the best seed-`tune_seed` score; `None` for an incomplete or all-failed grid."""
    return grid_winner(cell, records, threads, tune_seed)[0]
