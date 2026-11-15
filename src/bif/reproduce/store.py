"""Append-only JSONL with one record per (run, k); a run is (cell, hyperparameters, seed, threads)."""

import hashlib
import json
from pathlib import Path
from typing import Any

from bif.checkpoints import G_CHECKPOINTS, LEGACY_G_CHECKPOINTS
from bif.paths import OUTPUTS_DIR

RESULTS_FILE = OUTPUTS_DIR / "reproduction" / "results.jsonl"

RunKey = tuple[str, str, int, int]


def hp_hash(hparams: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(hparams, sort_keys=True).encode()).hexdigest()[:10]


def run_key(record: dict[str, Any]) -> RunKey:
    return (record["cell_id"], record["hp_hash"], int(record["seed"]), int(record["threads"]))


def record_dataset(record: dict[str, Any]) -> str:
    """Dataset of a record (from its cell id "<table>/<dataset>/<variant>")."""
    return str(record.get("dataset") or record["cell_id"].split("/")[1])


def is_current(record: dict[str, Any]) -> bool:
    """Whether the record was computed with the model g now assigned to its dataset.

    Records written before the g_checkpoint field existed used LEGACY_G_CHECKPOINTS.
    Datasets without an assigned model g (MNIST has its own classifier) are always current.
    """
    dataset = record_dataset(record)
    if dataset not in G_CHECKPOINTS:
        return True
    used = record.get("g_checkpoint", LEGACY_G_CHECKPOINTS.get(dataset))
    return bool(used == G_CHECKPOINTS[dataset])


def read_records(path: Path = RESULTS_FILE, current_only: bool = True) -> list[dict[str, Any]]:
    """Records of the results file; by default only those computed with the current model g."""
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in records if is_current(r)] if current_only else records


def done_keys(path: Path = RESULTS_FILE) -> set[RunKey]:
    """Runs already in the file; a record computed with another model g does not count."""
    return {run_key(r) for r in read_records(path)}


def append_records(records: list[dict[str, Any]], path: Path = RESULTS_FILE) -> None:
    """All records of one run are written together, so a run is either complete or absent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
