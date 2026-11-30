"""Aggregation of JSONL records into per-cell series, statuses and the tuning winners."""

import itertools
from typing import Any

from bif.reproduce.cells import Cell, base_hparams
from bif.reproduce.criterion import PaperValue, Status, mnist_ref, status, table1_ref, table2_ref
from bif.reproduce.store import hp_hash

GRID_LR = [0.001, 0.01, 0.05]
GRID_ALPHA = [0.01, 0.1, 1]
GRID_EPOCHS = [5, 10]

# `--tune-val`: the authors' 2020 grid of each local variant of Table 1, both run without KL
# (git history: parameters.txt of df5400d, results in `sampling_nokl`, and of 1cd3d71,
# `point_nokl`). Keys in product order: the first one varies slowest.
VAL_GRIDS: dict[str, dict[str, list[float]]] = {
    "inst-samp": {
        "lr": [0.1, 0.01],
        "epochs": [5, 10, 20, 50],
        "batch": [110],
        "num_Dir_samples": [20, 50, 100],
    },
    "inst-pe": {
        "lr": [0.01, 0.05, 0.1],
        "epochs": [3, 5, 10, 20, 50],
        "batch": [10, 50, 110, 200],
    },
}
# hyperparameter of a selection run: train on the first 80% of the training part and score
# on the last 20%, never on the test set (`bif.train_network.get_data`)
SPLIT_KEY = "split"
VAL_SPLIT = "val"
VAL_SEEDS = [0, 1]  # seeds of the selection runs
VAL_GRID_SOURCE = "val-grid"  # hp_source of the selection runs (not shown in the tables)
VAL_SOURCE = "val"  # hp_source of the winner's runs on the test set

# k -> seed -> value (successful runs only)
Series = dict[int | None, dict[int, float]]
# k -> seeds whose run failed (non-finite switches, record value null)
Failures = dict[int | None, set[int]]


def newest_records(
    records: list[dict[str, Any]], cell_id: str, hash_: str, threads: int
) -> dict[int | None, dict[int, dict[str, Any]]]:
    """Newest record by k and seed; --force reruns replace older ones."""
    out: dict[int | None, dict[int, dict[str, Any]]] = {}
    for r in sorted(records, key=lambda r: str(r.get("timestamp", ""))):
        if r["cell_id"] == cell_id and r["hp_hash"] == hash_ and r["threads"] == threads:
            out.setdefault(r["k"], {})[int(r["seed"])] = r
    return out


def _latest(
    records: list[dict[str, Any]], cell_id: str, hash_: str, threads: int
) -> dict[int | None, dict[int, float | None]]:
    """Newest value by k and seed (None for a failed run); --force reruns replace older ones."""
    return {
        k: {seed: None if r["value"] is None else float(r["value"]) for seed, r in by_seed.items()}
        for k, by_seed in newest_records(records, cell_id, hash_, threads).items()
    }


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


def leak_values(
    records: list[dict[str, Any]], cell_id: str, hash_: str, threads: int, seeds: list[int]
) -> dict[int, tuple[float, float] | None]:
    """(leak, leak_truth) of the newest successful run of each of `seeds` (Table 1, no k).

    None for a run whose record has no leak fields (written before they existed).
    """
    by_seed = newest_records(records, cell_id, hash_, threads).get(None, {})
    return {
        seed: (float(r["leak"]), float(r["leak_truth"]))
        if "leak" in r and "leak_truth" in r
        else None
        for seed, r in sorted(by_seed.items())
        if seed in seeds and r["value"] is not None
    }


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


def _best_config(
    cell: Cell,
    records: list[dict[str, Any]],
    threads: int,
    configs: list[dict[str, Any]],
    seeds: list[int],
) -> tuple[dict[str, Any] | None, str]:
    """Configuration with the best score, the mean over k and `seeds`, and why it may be None.

    The reason is "ok", "incomplete" (a configuration has no result yet for one of `seeds`: a
    winner of a partial grid would present an incomplete search as tuned) or "all_failed". A
    configuration that failed on one of `seeds` (non-finite switches) is complete but loses
    to every successful one; the first configuration wins ties.
    """
    own = [r for r in records if r["cell_id"] == cell.cell_id and r["threads"] == threads]
    best: tuple[float, dict[str, Any]] | None = None
    for hp in configs:
        latest = _latest(own, cell.cell_id, hp_hash(hp), threads)
        if any(seed not in latest.get(k, {}) for k in cell.k_values for seed in seeds):
            return None, "incomplete"
        values = [latest[k][seed] for k in cell.k_values for seed in seeds]
        if any(v is None for v in values):
            continue
        score = sum(v for v in values if v is not None) / len(values)
        if best is None or score > best[0]:
            best = (score, hp)
    if best is None:
        return None, "all_failed"
    return best[1], "ok"


def grid_winner(
    cell: Cell, records: list[dict[str, Any]], threads: int, tune_seed: int = 0
) -> tuple[dict[str, Any] | None, str]:
    """Best grid configuration by its seed-`tune_seed` score (mean over k) and why it may be None.

    Reasons and ties as in `_best_config`.
    """
    return _best_config(cell, records, threads, grid_hparams(cell), [tune_seed])


def pick_winner(
    cell: Cell, records: list[dict[str, Any]], threads: int, tune_seed: int = 0
) -> dict[str, Any] | None:
    """Grid configuration with the best seed-`tune_seed` score; `None` for an incomplete or all-failed grid."""
    return grid_winner(cell, records, threads, tune_seed)[0]


def val_tunable(cell: Cell) -> bool:
    """Whether `--tune-val` tunes the cell: inst-samp and inst-pe of Table 1."""
    return cell.table == "table1" and cell.variant in VAL_GRIDS


def val_grid_hparams(cell: Cell) -> list[dict[str, Any]]:
    """The variant's grid of `VAL_GRIDS` without KL, each configuration on the validation split.

    alpha keeps its params.yml value (without KL it has no effect), and so does
    num_Dir_samples of inst-pe (a point estimate draws no samples).
    """
    if not val_tunable(cell):
        raise ValueError(f"{cell.cell_id}: only inst-samp and inst-pe of Table 1 have a val grid")
    grid = VAL_GRIDS[cell.variant]
    base = {**base_hparams(cell), "kl_term": 0}
    return [
        {**base, **dict(zip(grid, values, strict=True)), SPLIT_KEY: VAL_SPLIT}
        for values in itertools.product(*grid.values())
    ]


def without_split(hparams: dict[str, Any]) -> dict[str, Any]:
    """The hyperparameters of the same configuration trained on the whole training part."""
    return {k: v for k, v in hparams.items() if k != SPLIT_KEY}


def val_winner(
    cell: Cell, records: list[dict[str, Any]], threads: int
) -> tuple[dict[str, Any] | None, str]:
    """Best validation configuration by its mean over `VAL_SEEDS`, without the split, and why it may be None.

    The winner is what `--tune-val` runs on the test set (source `val`). Reasons and ties as
    in `_best_config`: a configuration that failed on either seed loses to every successful
    one, and a configuration without a run of both seeds leaves the cell without a winner.
    """
    hp, reason = _best_config(cell, records, threads, val_grid_hparams(cell), VAL_SEEDS)
    return (None if hp is None else without_split(hp)), reason
