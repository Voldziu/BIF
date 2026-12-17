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
VALUE = "value"  # the post-hoc accuracy of the architecture experiment's records
TEST_STAGE = "test"

Record = dict[str, Any]
_Key = tuple[float, int, int]  # (lr, seed, k)


def _values(
    records: Sequence[Record], candidate: str, stage: str, field: str = VALUE
) -> dict[_Key, float]:
    """Measure `field` per (lr, seed, k); a later record of the same run (a --force rerun) replaces an earlier one.

    Records without the field (or with None in it) are skipped.
    """
    out: dict[_Key, float] = {}
    for r in records:
        if r["candidate"] == candidate and r["stage"] == stage and r.get(field) is not None:
            out[(float(r["lr"]), int(r["seed"]), int(r["k"]))] = float(r[field])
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


def test_mean_std(
    records: Sequence[Record],
    candidate: str,
    k: int,
    *,
    field: str = VALUE,
    stage: str = TEST_STAGE,
) -> tuple[float, float] | None:
    """Stage-2 mean and std (ddof=1) at the chosen lr; None unless all test seeds are present.

    `field` and `stage` pick another measure of the same runs (the robust evaluation: stage
    "robust", whose records carry the lr chosen from the same validation records).
    """
    lr = choose_lr(records, candidate)
    if lr is None:
        return None
    values = _values(records, candidate, stage, field)
    if any((lr, s, k) not in values for s in TEST_SEEDS):
        return None
    return mean_std([values[(lr, s, k)] for s in TEST_SEEDS])


test_mean_std.__test__ = False  # type: ignore[attr-defined]  # not a pytest test despite the name


def reference(
    records: Sequence[Record], k: int, *, field: str = VALUE, stage: str = TEST_STAGE
) -> PaperValue | None:
    """Tuned mlp-paper from stage 2 (decision 6): tuned against tuned, so new networks are not favoured."""
    ms = test_mean_std(records, REFERENCE, k, field=field, stage=stage)
    if ms is None:
        return None
    return PaperValue(value=ms[0], sigma=ms[1], source=f"tuned {REFERENCE}")


def statuses(
    records: Sequence[Record], candidate: str, *, field: str = VALUE, stage: str = TEST_STAGE
) -> dict[int, Status]:
    """Reproduction statuses with the tuned reference in place of the paper value; no reference -> BRAK.

    The tolerance floor 0.01 is in the units of the measure (a probability for the confidence drop).
    """
    out: dict[int, Status] = {}
    for k in KS:
        ref = reference(records, k, field=field, stage=stage)
        ms = test_mean_std(records, candidate, k, field=field, stage=stage)
        out[k] = "BRAK" if ref is None else status(None if ms is None else ms[0], ref, "mnist")
    return out


def meets_criterion(
    records: Sequence[Record], candidate: str, *, field: str = VALUE, stage: str = TEST_STAGE
) -> bool:
    """Not worse than the reference beyond tolerance for every k; LEPSZE passes as well."""
    s = statuses(records, candidate, field=field, stage=stage)
    return all(v in ("ZGODNE", "LEPSZE") for v in s.values())


def _cost(records: Sequence[Record], candidate: str, stage: str) -> tuple[int, int]:
    r = next(r for r in records if r["candidate"] == candidate and r["stage"] == stage)
    return int(r["mult_adds"]), int(r["params"])


def winner(
    records: Sequence[Record],
    candidates: Sequence[str],
    *,
    fields: Sequence[str] = (VALUE,),
    stage: str = TEST_STAGE,
) -> str | None:
    """Decision 7: fewest mult-adds among candidates meeting the criterion, tie -> fewer params.

    The reference is excluded; the paper row is never a candidate, since only stage-2 records count.
    Leak is diagnostic and plays no part.
    The robust winner (decision 7 of the robust evaluation) passes `fields` of both measures:
    a candidate must meet the criterion for each of them.
    """
    passing = [
        c
        for c in candidates
        if c != REFERENCE and all(meets_criterion(records, c, field=f, stage=stage) for f in fields)
    ]
    if not passing:
        return None
    return min(passing, key=lambda c: _cost(records, c, stage))


def paper_row(records: Sequence[Record], k: int) -> tuple[float, float] | None:
    """Mean and std of the untuned paper row over its seeds (stage "paper", any number of seeds)."""
    values = _values(records, REFERENCE, "paper")
    per_seed = [v for (_, _, kk), v in sorted(values.items()) if kk == k]
    return mean_std(per_seed) if per_seed else None
