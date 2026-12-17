"""Robust criterion, robust winner and the robust report on made-up records."""

import random
from typing import Any

from bif.importance_network.analysis import KS, meets_criterion, statuses, winner
from bif.importance_network.robust import LABEL_CODER, RANDOM, RANDOM_INK
from bif.importance_network.robust_report import (
    CONF_DROP,
    DASH,
    ROBUST_FIELDS,
    SUFFICIENCY,
    render,
)
from bif.mnist.importance_networks import CANDIDATES, cost

SEEDS = (0, 1, 2, 3, 4)
LRS = (1e-3, 3e-3, 1e-2)
Record = dict[str, Any]


def _base(name: str, stage: str, lr: float | None, seed: int, k: int) -> Record:
    c = cost(name) if name in CANDIDATES else None
    return {
        "candidate": name,
        "lr": lr,
        "stage": stage,
        "seed": seed,
        "k": k,
        "params": None if c is None else c.params,
        "mult_adds": None if c is None else c.mult_adds,
        "threads": 2,
        "env": "env",
        "git_commit": "abc",
    }


def records(
    sufficiency: dict[str, float] | None = None,
    conf_drop: dict[str, float] | None = None,
    swap: dict[str, float] | None = None,
    missing: tuple[str, ...] = (),
) -> list[Record]:
    """Stage 1 (lr 3e-3 wins), stage 2 and robust records for all 13 candidates.

    Every candidate gets the reference's means (0.8 sufficiency, 0.2 drop) unless overridden;
    seeds add ±0.002, so the tolerance is the floor 0.01.
    """
    sufficiency, conf_drop, swap = sufficiency or {}, conf_drop or {}, swap or {}
    out: list[Record] = []
    for c in CANDIDATES:
        for lr in LRS:
            for s in (0, 1):
                out += [{**_base(c, "val", lr, s, k), "value": 0.9 - abs(lr - 3e-3)} for k in KS]
        for s in SEEDS:
            noise = 0.001 * (s - 2)
            out += [{**_base(c, "test", 3e-3, s, k), "value": 0.9 + noise} for k in KS]
            if c in missing:
                continue
            out += [
                {
                    **_base(c, "robust", 3e-3, s, k),
                    "posthoc": 0.9 + noise,
                    "sufficiency": sufficiency.get(c, 0.8) + noise,
                    "sufficiency_alt": sufficiency.get(c, 0.8) + noise + 0.003,
                    "flip": 0.1,
                    "conf_drop": conf_drop.get(c, 0.2) + noise,
                    "swap_sufficiency": swap.get(c, 0.6),
                    "probe": 0.95,
                }
                for k in KS
            ]
    for s in SEEDS:
        for k in KS:
            empty = dict.fromkeys(("posthoc", "sufficiency", "sufficiency_alt", "flip",
                                   "conf_drop", "swap_sufficiency", "probe"))  # fmt: skip
            out.append({**_base(RANDOM, "robust", None, s, k), **empty, "posthoc": 0.55,
                        "sufficiency": 0.55, "sufficiency_alt": 0.56, "flip": 0.0,
                        "conf_drop": 0.001})  # fmt: skip
            out.append({**_base(RANDOM_INK, "robust", None, s, k), **empty, "flip": 0.02,
                        "conf_drop": 0.05})  # fmt: skip
            out.append({**_base(LABEL_CODER, "robust", None, s, k), **empty, "posthoc": 0.9,
                        "sufficiency": 0.52, "sufficiency_alt": 0.53, "probe": 1.0})  # fmt: skip
    return out


def _robust_winner(rs: list[Record]) -> str | None:
    return winner(rs, CANDIDATES, fields=ROBUST_FIELDS, stage="robust")


# --- 4.1 criterion -----------------------------------------------------------------------------

LOW = {c: 0.5 for c in CANDIDATES if c != "mlp-paper"}


def test_a_candidate_meeting_one_criterion_is_not_the_winner() -> None:
    rs = records(sufficiency=LOW | {"global": 0.8}, conf_drop=LOW | {"global": 0.05})
    assert meets_criterion(rs, "global", field=SUFFICIENCY, stage="robust")
    assert not meets_criterion(rs, "global", field=CONF_DROP, stage="robust")
    assert _robust_winner(rs) is None
    row = next(line for line in render(rs).splitlines() if line.startswith("| `global` | tak"))
    assert row == "| `global` | tak | nie | nie |"


def test_no_robust_winner_when_nobody_meets_both() -> None:
    rs = records(sufficiency=LOW, conf_drop=LOW)
    assert _robust_winner(rs) is None
    assert "Zwycięzcy odpornego nie ma" in render(rs)


def test_robust_winner_is_the_cheapest_meeting_both() -> None:
    rs = records()  # everybody equals the reference
    cheapest = min(
        (c for c in CANDIDATES if c != "mlp-paper"),
        key=lambda c: (cost(c).mult_adds, cost(c).params),
    )
    assert _robust_winner(rs) == cheapest
    assert f"Zwycięzca odporny: **`{cheapest}`**" in render(rs)


def test_higher_confidence_drop_is_better() -> None:
    rs = records(conf_drop={"global": 0.5})
    assert set(statuses(rs, "global", field=CONF_DROP, stage="robust").values()) == {"LEPSZE"}


def test_robust_records_leave_the_old_criterion_alone() -> None:
    rs = records(sufficiency=LOW, conf_drop=LOW)
    old_only = [r for r in rs if r["stage"] != "robust"]
    for c in CANDIDATES:
        assert statuses(rs, c) == statuses(old_only, c)
    assert winner(rs, CANDIDATES) == winner(old_only, CANDIDATES)


# --- 4.2 report --------------------------------------------------------------------------------


def test_report_has_every_candidate_and_both_measures() -> None:
    text = render(records())
    for c in CANDIDATES:
        assert f"`{c}`" in text
    for heading in ("## Wystarczalność treści", "spadek pewności", "zmiana klasy",
                    "## Accuracy post hoc", "## Diagnostyka miary", "## Stabilność"):  # fmt: skip
        assert heading in text
    assert "poziom odniesienia `random-ink`" in text
    assert "learning rate" in text.lower() and "starą miarą" in text


def test_missing_candidate_shows_dashes_and_brak() -> None:
    text = render(records(missing=("mlp-3",)))
    row = next(
        line for line in text.split("## Wierność")[0].splitlines() if line.startswith("| `mlp-3`")
    )
    assert DASH in row and "**BRAK**" in row


def test_diagnostics_do_not_change_the_status() -> None:
    good = records(swap={"global": 0.6})
    bad = records(swap={"global": 0.05})
    for f in ROBUST_FIELDS:
        assert statuses(good, "global", field=f, stage="robust") == statuses(
            bad, "global", field=f, stage="robust"
        )
    assert _robust_winner(good) == _robust_winner(bad)


def test_label_coder_row_in_the_report() -> None:
    row = next(line for line in render(records()).splitlines() if "koder etykiety" in line)
    assert "1.000 / 1.000 / 1.000 / 1.000 / 1.000" in row  # class from the patches alone
    assert "0.900 / 0.900" in row  # old measure
    assert "0.520 / 0.520" in row  # new measure


def test_stability_reports_the_largest_difference() -> None:
    assert "**0.010**" in render(records())  # random: 0.56 vs 0.55


def test_nan_runs_are_marked() -> None:
    rs = records()
    for r in rs:
        if r["candidate"] == "cnn-wide-half" and r["seed"] == 3 and r["stage"] == "robust":
            r["sufficiency"] = float("nan")
        if r["candidate"] == "cnn-neigh-half" and r["seed"] == 4 and r["stage"] == "test":
            r["epoch_losses"] = [3.0, float("nan")]  # a diverged training, as stage 2 stores it
    text = render(rs)
    assert "`cnn-wide-half` †" in text and "`cnn-neigh-half` †" in text
    assert "`cnn-neigh-half` seed 4, `cnn-wide-half` seed 3" in text


def test_report_is_deterministic() -> None:
    rs = records()
    shuffled = list(rs)
    random.Random(0).shuffle(shuffled)
    assert render(rs) == render(shuffled)
