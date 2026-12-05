"""Learning-rate choice, quality criterion and winner over result records (decisions 5-7).

Pure functions over the record dicts of outputs/importance-network/results.jsonl: no training, no IO.
Cost comes from the records' params and mult_adds, so the candidate registry is not needed here.
"""

from collections.abc import Sequence
from typing import Any

from bif.reproduce.criterion import PaperValue, Status, status
from bif.reproduce.runner import mean_std

KS = (1, 2, 3, 4, 5)
LRS = (1e-3, 3e-3, 1e-2)
VAL_SEEDS = (0, 1)
TEST_SEEDS = (0, 1, 2, 3, 4)
REFERENCE = "mlp-paper"

Record = dict[str, Any]
_Key = tuple[float, int, int]  # (lr, seed, k)


def _values(records: Sequence[Record], candidate: str, stage: str) -> dict[_Key, float]:
    """Accuracy per (lr, seed, k); a later record of the same run (a --force rerun) replaces an earlier one."""
    out: dict[_Key, float] = {}
    for r in records:
        if r["candidate"] == candidate and r["stage"] == stage:
            out[(float(r["lr"]), int(r["seed"]), int(r["k"]))] = float(r["value"])
    return out


def choose_lr(records: Sequence[Record], candidate: str) -> float | None:
    """Highest mean validation accuracy over seeds and k; a tie goes to the smaller lr.

    An incomplete grid gives no choice, so a half-finished stage 1 never picks a learning rate.
    """
    values = _values(records, candidate, "val")
    keys = [(lr, s, k) for lr in LRS for s in VAL_SEEDS for k in KS]
    if any(key not in values for key in keys):
        return None
    n = len(VAL_SEEDS) * len(KS)
    means = {lr: sum(values[(lr, s, k)] for s in VAL_SEEDS for k in KS) / n for lr in LRS}
    best = max(means.values())
    return min(lr for lr, m in means.items() if m == best)


def chosen_lrs(records: Sequence[Record], candidates: Sequence[str]) -> dict[str, float]:
    chosen = {c: choose_lr(records, c) for c in candidates}
    return {c: lr for c, lr in chosen.items() if lr is not None}


def test_mean_std(records: Sequence[Record], candidate: str, k: int) -> tuple[float, float] | None:
    """Stage-2 mean and std (ddof=1) at the chosen lr; None unless all test seeds are present."""
    lr = choose_lr(records, candidate)
    if lr is None:
        return None
    values = _values(records, candidate, "test")
    if any((lr, s, k) not in values for s in TEST_SEEDS):
        return None
    return mean_std([values[(lr, s, k)] for s in TEST_SEEDS])


test_mean_std.__test__ = False  # type: ignore[attr-defined]  # not a pytest test despite the name


def reference(records: Sequence[Record], k: int) -> PaperValue | None:
    """Tuned mlp-paper from stage 2 (decision 6): tuned against tuned, so new networks are not favoured."""
    ms = test_mean_std(records, REFERENCE, k)
    if ms is None:
        return None
    return PaperValue(value=ms[0], sigma=ms[1], source=f"tuned {REFERENCE}")


def statuses(records: Sequence[Record], candidate: str) -> dict[int, Status]:
    """Reproduction statuses with the tuned reference in place of the paper value; no reference -> BRAK."""
    out: dict[int, Status] = {}
    for k in KS:
        ref = reference(records, k)
        ms = test_mean_std(records, candidate, k)
        out[k] = "BRAK" if ref is None else status(None if ms is None else ms[0], ref, "mnist")
    return out


def meets_criterion(records: Sequence[Record], candidate: str) -> bool:
    """Not worse than the reference beyond tolerance for every k; LEPSZE passes as well."""
    return all(s in ("ZGODNE", "LEPSZE") for s in statuses(records, candidate).values())


def _cost(records: Sequence[Record], candidate: str) -> tuple[int, int]:
    r = next(r for r in records if r["candidate"] == candidate and r["stage"] == "test")
    return int(r["mult_adds"]), int(r["params"])


def winner(records: Sequence[Record], candidates: Sequence[str]) -> str | None:
    """Decision 7: fewest mult-adds among candidates meeting the criterion, tie -> fewer params.

    The reference is excluded; the paper row is never a candidate, since only stage-2 records count.
    Leak is diagnostic and plays no part.
    """
    passing = [c for c in candidates if c != REFERENCE and meets_criterion(records, c)]
    if not passing:
        return None
    return min(passing, key=lambda c: _cost(records, c))


def paper_row(records: Sequence[Record], k: int) -> tuple[float, float] | None:
    """Mean and std of the untuned paper row over its seeds (stage "paper", any number of seeds)."""
    values = _values(records, REFERENCE, "paper")
    per_seed = [v for (_, _, kk), v in sorted(values.items()) if kk == k]
    return mean_std(per_seed) if per_seed else None
