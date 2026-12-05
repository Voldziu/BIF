"""Saved runs recomputed with the current code give bit-identical values (slow: BIF_SLOW=1).

Optimizations of time and memory must not change any result (change
`optimize-reproduce-runtime`): the saved base run of seed 0 of one cell per kind of cell is
recomputed through `run_spec` with its saved thread count and compared with `==`.
"""

import os
from typing import Any

import pytest
import torch

from bif.paths import DATA_DIR
from bif.reproduce import runner
from bif.reproduce.cells import Cell, base_hparams, build_matrix
from bif.reproduce.runner import RunSpec
from bif.reproduce.store import RESULTS_FILE, hp_hash, read_records
from bif.utils.env import env_fingerprint

pytestmark = [
    pytest.mark.skipif(os.environ.get("BIF_SLOW") != "1", reason="takes minutes; set BIF_SLOW=1"),
    pytest.mark.skipif(not RESULTS_FILE.exists(), reason=f"no results file {RESULTS_FILE}"),
]

MATRIX = {c.cell_id: c for c in build_matrix()}
# every variant on its cheapest dataset (xor in Table 1, credit in Table 2) and MNIST
CASES = [
    "t1/xor/global",
    "t1/xor/inst-samp",
    "t1/xor/inst-pe",
    "t2/credit/local-params",
    "t2/credit/local-paper-b1",
    "t4/mnist/local",
]
# data that is not in the repository
DATA = {
    "credit": DATA_DIR / "Kaggle_Credit" / "creditcard.csv",
    "mnist": DATA_DIR / "MNIST" / "raw",
}


def saved_base_run(cell: Cell) -> list[dict[str, Any]]:
    """Records (one per k) of the saved base run of seed 0; the newest wins, as in the report."""
    base = hp_hash(base_hparams(cell))
    found = sorted(
        (
            r
            for r in read_records(RESULTS_FILE)
            if r["cell_id"] == cell.cell_id
            and r.get("hp_source") == "base"
            and r["hp_hash"] == base
            and r["seed"] == 0
        ),
        key=lambda r: str(r["timestamp"]),
    )
    if not found:
        return []
    threads = found[-1]["threads"]
    return list({r["k"]: r for r in found if r["threads"] == threads}.values())


def by_k(records: list[dict[str, Any]]) -> dict[int | None, tuple[Any, Any]]:
    """Value of each k (None for a failed run) and the Dirichlet summary of global runs (Fig. 2)."""
    return {r["k"]: (r["value"], r.get("dirichlet")) for r in records}


@pytest.mark.parametrize("cell_id", CASES)
def test_recomputed_run_equals_saved(cell_id: str) -> None:
    cell = MATRIX[cell_id]
    data = DATA.get(cell.dataset)
    if data is not None and not data.exists():
        pytest.skip(f"{data} not found")
    saved = saved_base_run(cell)
    if not saved:
        pytest.skip(f"no base run of seed 0 of {cell_id} in {RESULTS_FILE}")
    threads = int(saved[0]["threads"])
    if saved[0].get("env") != env_fingerprint(threads):
        pytest.skip(f"saved on {saved[0].get('env')!r}; exact values are machine-specific")

    torch_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        recomputed = runner.run_spec(RunSpec(cell, saved[0]["hparams"], 0), threads, "recompute")
    finally:
        torch.set_num_threads(torch_threads)

    assert by_k(recomputed) == by_k(saved)
