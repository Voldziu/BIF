import copy
import json
import sys
from pathlib import Path

import pytest
import torch
from reference import lookup, record

import bif.run
from bif.paths import OUTPUTS_DIR
from bif.run import (
    NonFiniteSwitchesError,
    build_args,
    load_dataset_params,
    run_multi_k,
    run_once,
)


def test_build_args_loads_params_yml() -> None:
    args = build_args({"dataset": "xor"}, load_params=True)
    for key, value in load_dataset_params("xor").items():
        assert getattr(args, key) == value
    assert args.load_params == 1


def test_build_args_overrides_win() -> None:
    args = build_args({"dataset": "xor", "point_estimate": 1, "lr": 0.5}, load_params=True)
    assert args.point_estimate == 1
    assert args.lr == 0.5
    assert args.epochs == load_dataset_params("xor")["epochs"]

    plain = build_args({"dataset": "xor", "epochs": 1}, load_params=False)
    assert plain.load_params == 0
    assert plain.epochs == 1
    assert plain.batch == 200  # parser default, params.yml not applied


def test_run_multi_k_matches_run_once() -> None:
    # adult_short is in the repository; a short training keeps the test fast
    base = build_args(
        {"dataset": "adult_short", "seed": 0, "epochs": 1, "num_Dir_samples": 20},
        load_params=True,
    )
    multi = run_multi_k(copy.copy(base), [1, 3])
    assert multi is not None

    for k in (1, 3):
        single_args = copy.copy(base)
        single_args.ktop_real = k
        assert run_once(single_args) == multi[k]


def test_reference_lookup_unknown_machine(tmp_path: Path) -> None:
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"xor_seed0_mcc": {"known": {"value": 0.5}}}))
    assert lookup("xor_seed0_mcc", "known", ref) == 0.5
    assert lookup("xor_seed0_mcc", "other-machine", ref) is None
    record("xor_seed0_mcc", "other-machine", 0.25, ref)
    assert lookup("xor_seed0_mcc", "other-machine", ref) == 0.25
    with pytest.raises(ValueError):
        record("xor_seed0_mcc", "known", 0.9, ref)


def _nan_switches(*args: object, **kwargs: object) -> tuple[torch.Tensor, None, None, torch.Tensor]:
    S = torch.full((4, 11), 0.1)
    S[1, 3] = float("nan")
    return S, None, None, torch.zeros(4, 11)


def test_non_finite_switches_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bif.run, "train_switches", lambda *a, **k: None)
    monkeypatch.setattr(bif.run, "test_get_switches", _nan_switches)
    csv = OUTPUTS_DIR / "results" / "grad_results_xor.csv"
    before = csv.read_text() if csv.exists() else ""
    args = build_args({"dataset": "xor", "seed": 0, "switch_nn": 1, "point_estimate": 1})
    with pytest.raises(NonFiniteSwitchesError, match="1 non-finite"):
        run_once(copy.copy(args))
    with pytest.raises(NonFiniteSwitchesError):
        run_multi_k(copy.copy(args), [1, 3])
    after = csv.read_text() if csv.exists() else ""
    assert after == before  # no metric was written


def test_main_exits_on_non_finite_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(args: object) -> float:
        raise NonFiniteSwitchesError("xor: switches S contain NaN")

    monkeypatch.setattr(bif.run, "run_once", fail)
    monkeypatch.setattr(sys, "argv", ["bif", "--dataset", "xor", "--seed", "0"])
    with pytest.raises(SystemExit) as exc:
        bif.run.main()
    assert exc.value.code == 1
