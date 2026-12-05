from typing import Any

import pytest

from bif.importance_network.analysis import (
    KS,
    choose_lr,
    chosen_lrs,
    meets_criterion,
    paper_row,
    reference,
    statuses,
    winner,
)
from bif.importance_network.analysis import (
    test_mean_std as final_mean_std,
)

LRS = (1e-3, 3e-3, 1e-2)
COST = {
    "mlp-paper": (341_749, 339_900),
    "mlp-30": (25_069, 24_990),
    "cnn-neigh": (2_161, 157_584),
    "cnn-local": (17, 784),
    "global": (49, 0),
}


def rec(
    candidate: str,
    lr: float,
    stage: str,
    seed: int,
    k: int,
    value: float,
    leak: float | None = 0.0,
) -> dict[str, Any]:
    params, mult_adds = COST.get(candidate, (1000, 1000))
    return {
        "candidate": candidate,
        "lr": lr,
        "stage": stage,
        "seed": seed,
        "k": k,
        "value": value,
        "params": params,
        "mult_adds": mult_adds,
        "leak": leak,
    }


def val_grid(candidate: str, by_lr: dict[float, float]) -> list[dict[str, Any]]:
    return [
        rec(candidate, lr, "val", s, k, v) for lr, v in by_lr.items() for s in (0, 1) for k in KS
    ]


def final_runs(
    candidate: str, lr: float, means: dict[int, float], spread: float = 0.0, leak: float = 0.0
) -> list[dict[str, Any]]:
    """Five test seeds around the given per-k means (offsets sum to zero, so the mean is exact)."""
    offsets = (-2.0, -1.0, 0.0, 1.0, 2.0)
    return [
        rec(candidate, lr, "test", s, k, means[k] + spread * offsets[s], leak)
        for s in range(5)
        for k in KS
    ]


def tuned(
    candidate: str, means: dict[int, float], lr: float = 3e-3, **kw: Any
) -> list[dict[str, Any]]:
    """A candidate whose grid picks lr, plus its test runs at that lr."""
    grid = val_grid(candidate, {x: (0.9 if x == lr else 0.8) for x in LRS})
    return grid + final_runs(candidate, lr, means, **kw)


def flat(v: float) -> dict[int, float]:
    return dict.fromkeys(KS, v)


# reference: tuned mlp-paper at 0.975 for every k; spread 0.0037947 gives sigma 0.006 (ddof=1)
SIGMA_SPREAD = 0.006 / (2.5**0.5)


def ref_records() -> list[dict[str, Any]]:
    return tuned("mlp-paper", flat(0.975), spread=SIGMA_SPREAD)


# -- learning-rate choice (3.4) --


def test_choice_and_final_run() -> None:
    records = val_grid("cnn-neigh", {1e-3: 0.90, 3e-3: 0.92, 1e-2: 0.95})
    records += final_runs("cnn-neigh", 1e-2, flat(0.97)) + final_runs("cnn-neigh", 1e-3, flat(0.50))
    assert choose_lr(records, "cnn-neigh") == 1e-2
    assert final_mean_std(records, "cnn-neigh", 3) == pytest.approx((0.97, 0.0))


def test_tie_picks_smaller_lr() -> None:
    records = val_grid("mlp-30", {1e-3: 0.90, 3e-3: 0.95, 1e-2: 0.95})
    assert choose_lr(records, "mlp-30") == 3e-3


def test_incomplete_grid_has_no_choice() -> None:
    records = val_grid("mlp-30", {1e-3: 0.90, 3e-3: 0.95, 1e-2: 0.92})
    records = [r for r in records if not (r["lr"] == 1e-2 and r["seed"] == 1 and r["k"] == 5)]
    records += final_runs("mlp-30", 3e-3, flat(0.99))
    assert choose_lr(records, "mlp-30") is None
    assert final_mean_std(records, "mlp-30", 1) is None
    assert chosen_lrs(records, ["mlp-30"]) == {}
    assert winner(records + ref_records(), ["mlp-paper", "mlp-30"]) is None


def test_choice_ignores_test_and_paper_stages() -> None:
    records = val_grid("mlp-paper", {1e-3: 0.95, 3e-3: 0.90, 1e-2: 0.90})
    records += final_runs("mlp-paper", 1e-2, flat(0.99))
    records += [rec("mlp-paper", 3e-3, "paper", s, k, 0.999) for s in range(5) for k in KS]
    assert choose_lr(records, "mlp-paper") == 1e-3


def test_chosen_lrs_only_candidates_with_a_winner() -> None:
    records = val_grid("mlp-30", {1e-3: 0.9, 3e-3: 0.8, 1e-2: 0.8})
    assert chosen_lrs(records, ["mlp-30", "cnn-neigh"]) == {"mlp-30": 1e-3}


def test_test_mean_std_needs_all_five_seeds() -> None:
    records = tuned("mlp-30", flat(0.97))
    assert final_mean_std(records, "mlp-30", 1) is not None
    records = [r for r in records if not (r["stage"] == "test" and r["seed"] == 4 and r["k"] == 1)]
    assert final_mean_std(records, "mlp-30", 1) is None
    assert final_mean_std(records, "mlp-30", 2) is not None


def test_test_std_uses_ddof_1() -> None:
    mean, std = final_mean_std(tuned("mlp-30", flat(0.97), spread=0.01), "mlp-30", 1) or (0.0, 0.0)
    assert mean == pytest.approx(0.97)
    assert std == pytest.approx(0.01 * 2.5**0.5)


# -- quality criterion (4.1) --


def test_reference_is_tuned_mlp_paper() -> None:
    records = ref_records() + [
        rec("mlp-paper", 3e-3, "paper", s, k, 0.5) for s in range(5) for k in KS
    ]
    ref = reference(records, 3)
    assert ref is not None
    assert ref.value == pytest.approx(0.975)
    assert ref.sigma == pytest.approx(0.006)
    assert reference([], 3) is None


def test_candidate_within_tolerance() -> None:
    records = ref_records() + tuned("cnn-neigh", flat(0.965), lr=1e-2)
    assert statuses(records, "cnn-neigh") == dict.fromkeys(KS, "ZGODNE")
    assert meets_criterion(records, "cnn-neigh")


def test_better_than_reference_passes() -> None:
    records = ref_records() + tuned("cnn-neigh", flat(0.995))
    assert statuses(records, "cnn-neigh")[1] == "LEPSZE"
    assert meets_criterion(records, "cnn-neigh")


def test_candidate_below_tolerance_for_one_k() -> None:
    means = flat(0.975)
    means[1] = 0.975 - 0.013
    records = ref_records() + tuned("cnn-neigh", means)
    st = statuses(records, "cnn-neigh")
    assert st[1] == "ROZNICA"
    assert all(st[k] == "ZGODNE" for k in (2, 3, 4, 5))
    assert not meets_criterion(records, "cnn-neigh")


def test_minimum_tolerance_applies_with_tight_reference() -> None:
    records = tuned("mlp-paper", flat(0.975)) + tuned("mlp-30", flat(0.966))
    assert meets_criterion(records, "mlp-30")
    records = tuned("mlp-paper", flat(0.975)) + tuned("mlp-30", flat(0.964))
    assert not meets_criterion(records, "mlp-30")


def test_missing_results_are_brak_and_fail() -> None:
    records = ref_records() + val_grid("mlp-30", {1e-3: 0.9, 3e-3: 0.8, 1e-2: 0.8})
    assert statuses(records, "mlp-30") == dict.fromkeys(KS, "BRAK")
    assert not meets_criterion(records, "mlp-30")


def test_no_reference_means_nobody_passes() -> None:
    records = tuned("mlp-30", flat(0.99))
    assert statuses(records, "mlp-30") == dict.fromkeys(KS, "BRAK")
    assert not meets_criterion(records, "mlp-30")
    assert winner(records, ["mlp-30"]) is None


# -- winner (4.2) --


def test_measures_diverge_mult_adds_decides() -> None:
    records = ref_records() + tuned("cnn-neigh", flat(0.975)) + tuned("mlp-30", flat(0.975))
    assert winner(records, ["mlp-paper", "cnn-neigh", "mlp-30"]) == "mlp-30"


def test_tie_on_mult_adds_fewer_params_wins() -> None:
    a = tuned("a", flat(0.975))
    b = tuned("b", flat(0.975))
    for r in a:
        r["params"], r["mult_adds"] = 500, 100
    for r in b:
        r["params"], r["mult_adds"] = 400, 100
    assert winner(ref_records() + a + b, ["a", "b"]) == "b"


def test_global_can_win() -> None:
    records = ref_records() + tuned("global", flat(0.97)) + tuned("mlp-30", flat(0.98))
    assert winner(records, ["global", "mlp-30"]) == "global"


def test_no_winner() -> None:
    records = ref_records() + tuned("cnn-neigh", flat(0.90)) + tuned("mlp-30", flat(0.94))
    assert winner(records, ["mlp-paper", "cnn-neigh", "mlp-30"]) is None


def test_reference_and_paper_row_cannot_win() -> None:
    records = ref_records()
    records += [rec("mlp-paper", 3e-3, "paper", s, k, 0.999) for s in range(5) for k in KS]
    assert meets_criterion(records, "mlp-paper")
    assert winner(records, ["mlp-paper"]) is None
    records += tuned("mlp-30", flat(0.97))
    assert winner(records, ["mlp-paper", "mlp-30"]) == "mlp-30"


def test_high_leak_changes_nothing() -> None:
    base = ref_records() + tuned("mlp-30", flat(0.975), leak=0.1)
    leaky = ref_records() + tuned("mlp-30", flat(0.975), leak=9.9)
    leaky += tuned("cnn-local", flat(0.975), leak=10.0)
    assert statuses(base, "mlp-30") == statuses(leaky, "mlp-30")
    assert meets_criterion(leaky, "cnn-local")
    assert winner(leaky, ["mlp-30", "cnn-local"]) == "cnn-local"


# -- paper row --


def test_paper_row() -> None:
    records = [rec("mlp-paper", 3e-3, "paper", s, k, 0.9 + 0.01 * s) for s in range(5) for k in KS]
    records += ref_records()
    mean, std = paper_row(records, 2) or (0.0, 0.0)
    assert mean == pytest.approx(0.92)
    assert std == pytest.approx(0.01 * 2.5**0.5)
    assert paper_row([], 2) is None


def test_rerun_record_replaces_earlier_one() -> None:
    records = tuned("mlp-30", flat(0.97))
    records += [rec("mlp-30", 3e-3, "test", 0, 1, 0.97 - 0.05)]
    mean, _ = final_mean_std(records, "mlp-30", 1) or (0.0, 0.0)
    assert mean == pytest.approx(0.96)
