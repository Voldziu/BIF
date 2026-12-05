"""`bif-mnist --importance-network`: the default stays the paper path, unknown names fail early."""

import argparse
from typing import Any

import pytest
import torch as pt
from torch.utils.data import DataLoader, TensorDataset

import bif.mnist.switch_mnist_featimp as featimp
from bif.mnist.importance_networks import CANDIDATES, ConvPatchSelector, build_network
from bif.mnist.switch_model_wrapper import (
    BigBinarizedMnistNet,
    BigMnistPatchSelector,
    SwitchNetWrapper,
)
from bif.utils.env import env_fingerprint
from bif.utils.seed import set_seed

# Tab. 4 cell t4/mnist/local, seed 0, k = 1..5, as stored in outputs/reproduction/results.jsonl
TAB4_SEED0 = {
    "Darwin-arm64-Apple M5 Pro-torch2.14.1-threads2": [
        0.7913306451612904,
        0.9390120967741935,
        0.9788306451612904,
        0.9858870967741935,
        0.9863911290322581,
    ],
}


def _fail(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("must not be called for an unknown importance network")


def _fake_loaders() -> tuple[DataLoader[Any], DataLoader[Any]]:
    # no random numbers here, so the stubbed loader leaves the RNG to the models
    x = pt.linspace(0, 1, 8 * 784).reshape(8, 784)
    data = TensorDataset(x, (pt.arange(8) % 2).float())
    return DataLoader(data, batch_size=4), DataLoader(data, batch_size=4)


def _stub_training(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace data and training by stubs that record the selector and the RNG state."""
    seen: dict[str, Any] = {}

    def train_classifier(*_args: Any, **_kwargs: Any) -> float:
        seen["rng"] = pt.get_rng_state()
        return 0.0

    def train_selector(model: SwitchNetWrapper, *_args: Any, **_kwargs: Any) -> list[float]:
        seen["selector"] = model.selector
        return []

    monkeypatch.setattr(featimp, "load_two_label_mnist_data", lambda *a, **k: _fake_loaders())
    monkeypatch.setattr(featimp, "train_classifier", train_classifier)
    monkeypatch.setattr(featimp, "train_selector", train_selector)

    def local_switch_eval(*_args: Any, **kwargs: Any) -> list[float]:
        seen["tie_break"] = kwargs.get("tie_break", False)
        return []

    monkeypatch.setattr(featimp, "local_switch_eval", local_switch_eval)
    return seen


def test_default_is_the_paper_network() -> None:
    assert featimp.make_parser().parse_args([]).importance_network == "mlp-paper"


def test_unknown_name_is_a_parser_error_listing_the_names(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        featimp.make_parser().parse_args(["--importance-network", "nie-ma-takiej"])
    err = capsys.readouterr().err
    assert "nie-ma-takiej" in err
    assert all(name in err for name in CANDIDATES)


def test_unknown_name_fails_before_data_or_training(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("load_two_label_mnist_data", "train_classifier", "train_selector"):
        monkeypatch.setattr(featimp, name, _fail)
    ar = featimp.make_parser().parse_args([])
    ar.importance_network = "nie-ma-takiej"
    with pytest.raises(ValueError, match="available: " + ", ".join(CANDIDATES)):
        featimp.do_featimp_exp(ar)


def test_default_path_creates_the_same_models_with_the_same_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_seed(0)
    BigBinarizedMnistNet()
    BigMnistPatchSelector()
    expected = pt.get_rng_state()

    seen = _stub_training(monkeypatch)
    set_seed(0)
    featimp.do_featimp_exp(featimp.make_parser().parse_args(["--no-cuda"]))
    assert type(seen["selector"]) is BigMnistPatchSelector
    assert pt.equal(seen["rng"], expected)
    assert seen["tie_break"] is False  # the paper's `hard_select_data`, assertion included


def test_named_network_replaces_the_selector(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _stub_training(monkeypatch)
    ar = featimp.make_parser().parse_args(["--no-cuda", "--importance-network", "cnn-local"])
    featimp.do_featimp_exp(ar)
    assert isinstance(seen["selector"], ConvPatchSelector)
    assert seen["tie_break"] is True  # tied patch scores must not abort the run


def test_train_selector_returns_the_loss_of_every_epoch() -> None:
    set_seed(0)
    model = SwitchNetWrapper(build_network("cnn-local"), BigBinarizedMnistNet())
    train_loader, _ = _fake_loaders()
    losses = featimp.train_selector(model, train_loader, 3, 1e-3, pt.device("cpu"))
    assert len(losses) == 3
    assert all(isinstance(v, float) for v in losses)


def test_parser_namespace_has_the_option() -> None:
    ar = featimp.make_parser().parse_args(["--importance-network", "global"])
    assert isinstance(ar, argparse.Namespace)
    assert ar.importance_network == "global"


def test_default_run_gives_the_tab4_values_of_seed_0() -> None:
    """The real default path (data, training, evaluation) at 2 threads, as bif-reproduce runs it."""
    threads = pt.get_num_threads()
    pt.set_num_threads(2)
    try:
        expected = TAB4_SEED0.get(env_fingerprint())
        if expected is None:
            pytest.skip(f"no Tab. 4 values recorded for {env_fingerprint()!r}")
        ar = featimp.make_parser().parse_args(["--no-cuda", "--seed", "0"])
        set_seed(ar.seed)
        assert featimp.do_featimp_exp(ar) == expected
    finally:
        pt.set_num_threads(threads)
