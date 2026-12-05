from typing import Any

import pytest

from bif.reproduce.cells import base_hparams, build_matrix
from bif.reproduce.criterion import (
    PaperValue,
    load_reference,
    mnist_ref,
    status,
    table1_ref,
    table2_ref,
    tolerance,
)
from bif.reproduce.results import failures, series, series_status
from bif.reproduce.store import hp_hash


def test_reference_values() -> None:
    data = load_reference()
    syn3 = table1_ref(data, "nonlinear_additive", "inst-samp")
    assert syn3.value == pytest.approx(0.936)
    assert syn3.sigma == pytest.approx(0.107)
    assert table2_ref(data, "adult_short", "local", 5).value == pytest.approx(0.823)
    k1 = mnist_ref(data, 1)
    assert k1.value == pytest.approx(0.788)
    assert k1.sigma == pytest.approx(0.038)
    # every table-1 row of the paper is present (no global for syn4-6)
    assert set(data["table1"]["syn4"]) == {"inst-samp", "inst-pe"}
    assert set(data["table1"]["xor"]) == {"global", "inst-samp", "inst-pe"}


def test_sigma_zero_uses_threshold() -> None:
    ref = PaperValue(1.0, 0.0, "Tab.1 Syn1")
    assert tolerance(0.0, "mcc") == 0.02
    assert status(0.985, ref, "mcc") == "ZGODNE"


def test_below_paper_is_roznica() -> None:
    assert status(0.70, PaperValue(1.0, 0.0, "Tab.1 Syn1"), "mcc") == "ROZNICA"


def test_above_paper_is_lepsze() -> None:
    ref = PaperValue(0.765, 0.0588, "Tab.2 Adult Global k=3")
    assert status(0.90, ref, "acc") == "LEPSZE"
    assert status(0.80, ref, "acc") == "ZGODNE"  # within 2 * sigma


def test_missing_sigma_and_missing_mean() -> None:
    ref = PaperValue(0.5, None, "no sigma")
    assert tolerance(None, "acc") == 0.01
    assert status(0.505, ref, "acc") == "ZGODNE"
    assert status(0.48, ref, "acc") == "ROZNICA"
    assert status(None, ref, "acc") == "BRAK"


def _rec(
    cell_id: str, hp: dict[str, Any], seed: int, value: float | None, ts: str
) -> dict[str, Any]:
    return {
        "cell_id": cell_id,
        "k": None,
        "seed": seed,
        "value": value,
        "hp_hash": hp_hash(hp),
        "threads": 2,
        "timestamp": ts,
    }


def test_failed_seed_gives_nieudane() -> None:
    cell = next(c for c in build_matrix() if c.cell_id == "t1/syn4/inst-pe")
    hp = base_hparams(cell)
    recs = [_rec(cell.cell_id, hp, s, 0.84, "2026-11-15T10:00:00") for s in (0, 1, 2, 4)]
    recs.append(_rec(cell.cell_id, hp, 3, None, "2026-11-15T10:00:00"))
    s = series(recs, cell.cell_id, hp_hash(hp), 2)
    failed = failures(recs, cell.cell_id, hp_hash(hp), 2)
    assert s[None] == {0: 0.84, 1: 0.84, 2: 0.84, 4: 0.84}
    assert failed == {None: {3}}
    seeds = [0, 1, 2, 3, 4]
    # the mean of the 4 successful seeds would be ZGODNE; the failure takes precedence
    assert series_status(load_reference(), cell, s, seeds, failed) == {None: "NIEUDANE"}
    # a failed seed outside the requested series does not count
    assert series_status(load_reference(), cell, s, [0, 1, 2], failed) == {None: "ZGODNE"}


def test_newest_record_wins_between_failure_and_success() -> None:
    cell_id, hp = "t1/syn4/inst-pe", {"lr": 0.01}
    h = hp_hash(hp)
    failed = _rec(cell_id, hp, 0, None, "2026-11-15T10:00:00")
    ok = _rec(cell_id, hp, 0, 0.5, "2026-11-15T11:00:00")
    # a --force rerun that succeeded replaces the failure ...
    assert series([failed, ok], cell_id, h, 2) == {None: {0: 0.5}}
    assert failures([failed, ok], cell_id, h, 2) == {}
    # ... and a newer failure replaces an older success
    newer_failure = {**failed, "timestamp": "2026-11-15T12:00:00"}
    assert series([ok, newer_failure], cell_id, h, 2) == {None: {}}
    assert failures([ok, newer_failure], cell_id, h, 2) == {None: {0}}
