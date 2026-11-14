import copy
import json
from pathlib import Path

import pytest
from reference import lookup, record

from bif.run import build_args, load_dataset_params, run_multi_k, run_once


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
