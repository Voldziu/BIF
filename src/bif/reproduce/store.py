"""Append-only JSONL with one record per (run, k); a run is (cell, hyperparameters, seed, threads)."""

import hashlib
import json
from pathlib import Path
from typing import Any

from bif.paths import OUTPUTS_DIR

RESULTS_FILE = OUTPUTS_DIR / "reproduction" / "results.jsonl"

RunKey = tuple[str, str, int, int]


def hp_hash(hparams: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(hparams, sort_keys=True).encode()).hexdigest()[:10]


def run_key(record: dict[str, Any]) -> RunKey:
    return (record["cell_id"], record["hp_hash"], int(record["seed"]), int(record["threads"]))


def read_records(path: Path = RESULTS_FILE) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def done_keys(path: Path = RESULTS_FILE) -> set[RunKey]:
    return {run_key(r) for r in read_records(path)}


def append_records(records: list[dict[str, Any]], path: Path = RESULTS_FILE) -> None:
    """All records of one run are written together, so a run is either complete or absent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
