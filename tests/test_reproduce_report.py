from typing import Any

from bif.checkpoints import G_CHECKPOINTS
from bif.reproduce.cells import base_hparams, build_matrix
from bif.reproduce.report import render
from bif.reproduce.results import grid_hparams, val_grid_hparams, without_split
from bif.reproduce.store import hp_hash

MATRIX = {c.cell_id: c for c in build_matrix()}
SEEDS = [0, 1]


def rec(
    cell_id: str, seed: int, value: float | None, k: int | None = None, **extra: Any
) -> dict[str, Any]:
    cell = MATRIX[cell_id]
    hp = extra.pop("hparams", base_hparams(cell))
    return {
        "cell_id": cell_id,
        "k": k,
        "seed": seed,
        "value": value,
        "hparams": hp,
        "hp_hash": hp_hash(hp),
        "hp_source": extra.pop("hp_source", "base"),
        "g_checkpoint": G_CHECKPOINTS.get(cell.dataset),
        "threads": 2,
        "env": "test-env",
        "git_commit": "abc1234",
        "timestamp": f"2026-11-14T10:0{seed}:00+00:00",
        **extra,
    }


def records() -> list[dict[str, Any]]:
    tuned = grid_hparams(MATRIX["t1/syn4/inst-samp"])[0]
    return [
        rec("t1/xor/inst-samp", 0, 1.0),
        rec("t1/xor/inst-samp", 1, 0.97),
        rec("t1/syn4/inst-samp", 0, 0.30),
        rec("t1/syn4/inst-samp", 1, 0.32),
        *(
            rec("t1/syn4/inst-samp", 0, 0.5, hparams=hp, hp_source="grid")
            for hp in grid_hparams(MATRIX["t1/syn4/inst-samp"])[1:]
            if hp != base_hparams(MATRIX["t1/syn4/inst-samp"])  # resume never reruns the base
        ),
        rec("t1/syn4/inst-samp", 0, 0.81, hparams=tuned, hp_source="grid"),
        rec("t1/syn4/inst-samp", 1, 0.83, hparams=tuned, hp_source="grid"),
        rec("t2/credit/local-params", 0, 0.95, k=1),  # seed 1 missing -> BRAK
        rec(
            "t1/orange_skin/global",
            0,
            1.0,
            dirichlet={"mean": [0.25] * 4, "std": [0.05] * 4, "sum_std": 0.2},
        ),
        rec(
            "t1/nonlinear_additive/global",
            0,
            0.9,
            dirichlet={"mean": [0.25] * 4, "std": [0.1] * 4, "sum_std": 0.4},
        ),
    ]


def test_report_rows_and_statuses() -> None:
    text = render(list(MATRIX.values()), records(), SEEDS, threads=2)
    lines = text.splitlines()

    xor = next(line for line in lines if line.startswith("| Syn1 (xor) | inst, samp |"))
    assert "0.985 ± 0.021" in xor and "2/2" in xor and "1.000 ± 0.000" in xor
    assert "**ZGODNE**" in xor

    syn4 = [line for line in lines if line.startswith("| Syn4 (syn4) | inst, samp |")]
    assert len(syn4) == 3
    assert "bazowe" in syn4[0] and "**ROZNICA**" in syn4[0]
    assert "po strojeniu (lr=0.001, alpha=0.01, epochs=5)" in syn4[1] and "**ZGODNE**" in syn4[1]
    assert "na walidacji (nie uruchomiono)" in syn4[2] and "**BRAK**" in syn4[2]

    credit_k1 = next(
        line for line in lines if line.startswith("| Credit | local, params.yml (samp + KL) | 1 |")
    )
    assert "1/2" in credit_k1 and "**BRAK**" in credit_k1
    mnist = [line for line in lines if line.startswith("| MNIST 3 vs 8 |")]
    assert len(mnist) == 5 and all("**BRAK**" in line for line in mnist)

    assert "Teza papera" in text and "**potwierdzona**" in text
    assert "`abc1234`" in text and "`test-env`" in text


def test_report_is_deterministic() -> None:
    cells = list(MATRIX.values())
    assert render(cells, records(), SEEDS, 2) == render(cells, list(reversed(records())), SEEDS, 2)


def test_report_row_with_failed_seeds() -> None:
    recs = [rec("t1/syn5/inst-pe", s, v) for s, v in ((0, 0.70), (1, 0.80), (2, 0.90))]
    recs += [rec("t1/syn5/inst-pe", s, None, failure="nonfinite_switches") for s in (3, 4)]
    text = render(list(MATRIX.values()), recs, [0, 1, 2, 3, 4], threads=2)
    row = next(line for line in text.splitlines() if line.startswith("| Syn5 (syn5) | inst, pe |"))
    assert "0.800 ± 0.100" in row  # mean and std of the 3 successful seeds only
    assert "3/5, 2 NaN" in row
    assert "**NIEUDANE**" in row
    assert "**NIEUDANE**: choć jeden seed" in text


def val_records(cell_id: str, win: int, final: list[float], **extra: Any) -> list[dict[str, Any]]:
    """A complete validation grid (configuration `win` best) and the winner's test-set runs."""
    grid = val_grid_hparams(MATRIX[cell_id])
    recs = [
        rec(cell_id, s, 0.9 if i == win else 0.5, hparams=hp, hp_source="val-grid")
        for i, hp in enumerate(grid)
        for s in (0, 1)
    ]
    winner = without_split(grid[win])
    recs += [
        rec(cell_id, s, v, hparams=winner, hp_source="val", **extra) for s, v in enumerate(final)
    ]
    return recs


def test_report_val_row_and_leak() -> None:
    cell_id = "t1/syn4/inst-pe"
    recs = [
        rec(cell_id, s, v, leak=leak, leak_truth=0.5)
        for s, v, leak in ((0, 0.64, 1.0), (1, 0.66, 2.0))
    ]
    recs += val_records(cell_id, 7, [0.83, 0.85], leak=0.25, leak_truth=0.5)
    lines = render(list(MATRIX.values()), recs, SEEDS, threads=2).splitlines()

    base, val = [line for line in lines if line.startswith("| Syn4 (syn4) | inst, pe |")]
    assert base == (
        "| Syn4 (syn4) | inst, pe | bazowe | 0.650 ± 0.014 | 2/2 | 0.840 ± 0.015 | 0.030 "
        "| **ROZNICA** | 1.50 / 0.50 |"
    )
    assert val == (
        "| Syn4 (syn4) | inst, pe | na walidacji (lr=0.01, epochs=5, batch=200) | 0.840 ± 0.014 "
        "| 2/2 | 0.840 ± 0.015 | 0.030 | **ZGODNE** | 0.25 / 0.50 |"
    )
    assert "- Tab. 1 lokalne, bazowe hiperparametry: 0 / 12" in lines
    assert "- Tab. 1 lokalne, strojenie na walidacji: 1 / 12" in lines
    # the selection runs on the validation split get no rows of their own
    assert sum("| na walidacji (" in line for line in lines) == 12


def test_report_without_val_runs_or_leak_fields() -> None:
    lines = render(list(MATRIX.values()), records(), SEEDS, threads=2).splitlines()

    val_rows = [line for line in lines if "| na walidacji" in line]
    assert len(val_rows) == 12  # inst-samp and inst-pe of Syn1-6
    for line in val_rows:
        assert "| na walidacji (nie uruchomiono) | \u2013 | 0/2 |" in line
        assert line.endswith("| **BRAK** | \u2013 |")
    xor = next(line for line in lines if line.startswith("| Syn1 (xor) | inst, samp | bazowe |"))
    assert xor.endswith("| **ZGODNE** | \u2013 |")  # records written before the leak fields
    syn2 = next(line for line in lines if line.startswith("| Syn2 (orange_skin) | global"))
    assert syn2.endswith("| **BRAK** |  |")  # global cells have no leak
    assert "- Tab. 1 lokalne, strojenie na walidacji: 0 / 12" in lines
    assert (
        "| Dataset | Wariant | k | Hiperparametry | Nasze (średnia ± std) | n | Paper (± \u03c3) "
        "| Tolerancja | Status |"
    ) in lines  # Tables 2 and 4 have no leak column


def test_leak_of_successful_seeds_with_the_fields() -> None:
    cell_id = "t1/syn6/inst-samp"
    first = rec(cell_id, 0, 0.8, leak=1.0, leak_truth=0.25)
    for second, end in (
        (rec(cell_id, 1, 0.9), "| 1.00 / 0.25 (1/2) |"),  # a record without the fields
        (rec(cell_id, 1, None, failure="nonfinite_switches"), "| **NIEUDANE** | 1.00 / 0.25 |"),
    ):
        text = render(list(MATRIX.values()), [first, second], SEEDS, threads=2)
        row = next(
            line for line in text.splitlines() if line.startswith("| Syn6 (syn6) | inst, samp |")
        )
        assert row.endswith(end)


def test_val_runs_leave_other_rows_unchanged() -> None:
    cells = list(MATRIX.values())
    before = render(cells, records(), SEEDS, 2).splitlines()
    with_val = records() + val_records("t1/syn4/inst-samp", 0, [0.81, 0.83])
    after = render(cells, with_val, SEEDS, 2).splitlines()
    assert [a for b, a in zip(before, after, strict=True) if a != b] == [
        "| Syn4 (syn4) | inst, samp | na walidacji (lr=0.1, epochs=5, batch=110, "
        "num_Dir_samples=20) | 0.820 ± 0.014 | 2/2 | 0.819 ± 0.019 | 0.038 | **ZGODNE** | \u2013 |",
        "- Tab. 1 lokalne, strojenie na walidacji: 1 / 12",
    ]


def test_val_winner_equal_to_base_shows_the_base_runs() -> None:
    cell_id = "t1/xor/inst-pe"
    # configuration 7 of the inst-pe grid is the params.yml entry of xor
    assert without_split(val_grid_hparams(MATRIX[cell_id])[7]) == base_hparams(MATRIX[cell_id])
    recs = [rec(cell_id, 0, 0.98), rec(cell_id, 1, 1.0), *val_records(cell_id, 7, [])]
    text = render(list(MATRIX.values()), recs, SEEDS, threads=2)
    rows = [line for line in text.splitlines() if line.startswith("| Syn1 (xor) | inst, pe |")]
    assert rows[1].startswith(
        "| Syn1 (xor) | inst, pe | na walidacji (lr=0.01, epochs=5, batch=200) | 0.990 ± 0.014 "
        "| 2/2 |"
    )


def test_val_row_without_winner() -> None:
    grid = val_records("t1/syn5/inst-samp", 0, [])
    failed = [{**r, "value": None, "failure": "nonfinite_switches"} for r in grid]
    for recs, why in ((grid[:-1], "siatka niepełna"), (failed, "cała siatka nieudana")):
        text = render(list(MATRIX.values()), recs, SEEDS, threads=2)
        row = next(
            line
            for line in text.splitlines()
            if line.startswith("| Syn5 (syn5) | inst, samp | na walidacji")
        )
        assert row.startswith(f"| Syn5 (syn5) | inst, samp | na walidacji ({why}) | \u2013 | 0/2 |")
        assert row.endswith("| **BRAK** | \u2013 |")


def test_fig2_uses_newest_record_per_seed() -> None:
    old = rec(
        "t1/orange_skin/global",
        0,
        1.0,
        dirichlet={"mean": [0.9, 0.1], "std": [0.3, 0.3], "sum_std": 0.6},
    )
    new = {**old, "timestamp": "2026-11-15T10:00:00+00:00"}
    new["dirichlet"] = {"mean": [0.5, 0.5], "std": [0.1, 0.1], "sum_std": 0.2}
    for recs in ([old, new], [new, old]):
        text = render(list(MATRIX.values()), recs, SEEDS, threads=2)
        row = next(
            line for line in text.splitlines() if line.startswith("| Syn2 (orange_skin) | 0.")
        )
        assert "0.5000, 0.5000 | 0.200 |" in row


def oracle_entry(dataset: str, k: int, bound: float, **extra: Any) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "k": k,
        "bound": bound,
        "best_features": [10] if k == 1 else list(range(k)),
        "g_checkpoint": G_CHECKPOINTS[dataset],
        "threads": 2,
        **extra,
    }


def test_oracle_section_flags_unreachable_paper_value() -> None:
    recs = [rec("t2/adult_short/global", s, 0.645, k=1) for s in SEEDS]
    oracle = {
        "entries": [oracle_entry("adult_short", 1, 0.776), oracle_entry("adult_short", 3, 0.829)]
    }
    cells = list(MATRIX.values())
    with_oracle = render(cells, recs, SEEDS, 2, oracle).splitlines()
    adult_k1 = next(line for line in with_oracle if line.startswith("| Adult | 1 | 0.776 |"))
    assert "| 10 |" in adult_k1 and "0.782" in adult_k1 and "0.645 / \u2013" in adult_k1
    assert "paper > granica" in adult_k1
    adult_k3 = next(line for line in with_oracle if line.startswith("| Adult | 3 | 0.829 |"))
    assert "paper > granica" not in adult_k3  # paper 0.765 is reachable
    assert any(line.startswith("| Credit | 1 | \u2013 |") for line in with_oracle)  # no bound yet
    # statuses of Table 2 do not depend on the bound
    status_rows = [line for line in with_oracle if line.startswith("| Adult | global")]
    assert status_rows == [
        line
        for line in render(cells, recs, SEEDS, 2).splitlines()
        if line.startswith("| Adult | global")
    ]


def test_oracle_section_without_usable_bound() -> None:
    cells = list(MATRIX.values())
    stale = {"entries": [oracle_entry("adult_short", 1, 0.776, g_checkpoint="other.npy")]}
    other_threads = {"entries": [oracle_entry("adult_short", 1, 0.776, threads=6)]}
    for oracle in (None, stale, other_threads):
        text = render(cells, records(), SEEDS, 2, oracle)
        assert "Granica nie jest policzona" in text and "`uv run bif-reproduce --oracle`" in text
        assert "| Adult | 1 | 0.776" not in text
