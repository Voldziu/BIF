"""Shared model g and candidate runs (`bif.importance_network.core`) on 1-epoch training."""

from typing import Any

import pytest
import torch as pt
from torch.utils.data import DataLoader

import bif.mnist.switch_mnist_featimp as featimp
from bif.importance_network.core import (
    CandidateResult,
    SharedG,
    run_candidate,
    train_shared_g,
)
from bif.mnist.mnist_posthoc_accuracy_eval import test_posthoc_acc as posthoc_acc
from bif.mnist.mnist_utils import train_classifier
from bif.utils.seed import set_seed

KS = [1, 2, 3, 4, 5]
SHORT = {"classifier_epochs": 1, "switch_epochs": 1}


def _weights(module: pt.nn.Module) -> dict[str, pt.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _same(a: dict[str, pt.Tensor], b: dict[str, pt.Tensor]) -> bool:
    return a.keys() == b.keys() and all(pt.equal(a[k], b[k]) for k in a)


@pytest.fixture(scope="module")
def shared_test() -> SharedG:
    return train_shared_g(0, False, **SHORT)


@pytest.fixture(scope="module")
def shared_val() -> SharedG:
    return train_shared_g(0, True, **SHORT)


def test_same_g_for_two_candidates(shared_test: SharedG) -> None:
    before = _weights(shared_test.classifier)
    seen: list[dict[str, pt.Tensor]] = []
    train_selector = featimp.train_selector

    def spy(model: Any, *args: Any, **kwargs: Any) -> list[float]:
        seen.append(_weights(model.classifier))
        return train_selector(model, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(featimp, "train_selector", spy)
        run_candidate(shared_test, "mlp-3", 3e-3)
        run_candidate(shared_test, "global", 3e-3)
    assert len(seen) == 2
    assert _same(seen[0], before)
    assert _same(seen[1], before)
    assert _same(_weights(shared_test.classifier), before)


def test_same_g_for_two_calls_with_the_same_seed(shared_test: SharedG) -> None:
    again = train_shared_g(0, False, **SHORT)
    assert _same(_weights(again.classifier), _weights(shared_test.classifier))


def test_shared_g_equals_the_paper_path_g(
    shared_test: SharedG, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[dict[str, pt.Tensor]] = []

    def capture(classifier: pt.nn.Module, *args: Any, **kwargs: Any) -> float:
        acc = train_classifier(classifier, *args, **kwargs)
        captured.append(_weights(classifier))
        return acc

    monkeypatch.setattr(featimp, "train_classifier", capture)
    monkeypatch.setattr(featimp, "train_selector", lambda *a, **k: [])
    monkeypatch.setattr(featimp, "local_switch_eval", lambda *a, **k: [])
    ar = featimp.make_parser().parse_args(["--no-cuda", "--classifier-epochs", "1"])
    set_seed(0)
    featimp.do_featimp_exp(ar)
    assert len(captured) == 1
    assert _same(captured[0], _weights(shared_test.classifier))


def test_same_candidate_and_seed_give_identical_results(shared_test: SharedG) -> None:
    first = run_candidate(shared_test, "mlp-3", 1e-2)
    run_candidate(shared_test, "global", 1e-2)  # a candidate in between must not matter
    second = run_candidate(shared_test, "mlp-3", 1e-2)
    assert isinstance(first, CandidateResult)
    assert first.accuracies == second.accuracies
    assert first.leak == second.leak
    assert first.epoch_losses == second.epoch_losses
    assert sorted(first.accuracies) == KS
    assert sorted(first.leak) == KS
    assert len(first.epoch_losses) == SHORT["switch_epochs"]
    assert first.train_seconds > 0


def test_validation_run_is_evaluated_on_the_validation_part(
    shared_val: SharedG, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes: list[int] = []

    def count(label_a: int, label_b: int, loader: DataLoader[Any], device: pt.device) -> float:
        sizes.append(len(loader.dataset))  # type: ignore[arg-type]  # torch's Dataset stub has no __len__
        return posthoc_acc(label_a, label_b, loader, device)

    monkeypatch.setattr(featimp, "test_posthoc_acc", count)
    result = run_candidate(shared_val, "mlp-3", 3e-3)
    n_val = len(shared_val.eval_loader.dataset)  # type: ignore[arg-type]  # torch's Dataset stub has no __len__
    n_train = len(shared_val.train_loader.dataset)  # type: ignore[arg-type]  # torch's Dataset stub has no __len__
    assert n_val == round(0.2 * (n_val + n_train))
    assert sizes == [n_val] * 5
    assert sorted(result.accuracies) == KS
    assert all(0.0 <= a <= 1.0 for a in result.accuracies.values())


def test_unknown_candidate_fails_without_training(
    shared_test: SharedG, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> list[float]:
        raise AssertionError("must not train")

    monkeypatch.setattr(featimp, "train_selector", fail)
    with pytest.raises(ValueError, match="available:"):
        run_candidate(shared_test, "nie-ma-takiej", 3e-3)


@pytest.mark.parametrize("name", ["cnn-local", "cnn-local-half"])
def test_local_candidates_finish_despite_tied_patch_scores(shared_test: SharedG, name: str) -> None:
    # with 1-epoch training these networks give several patches of an image the same score,
    # which the assertion of `hard_select_data` rejects
    result = run_candidate(shared_test, name, 1e-3)
    assert sorted(result.accuracies) == KS
    assert all(0.0 <= a <= 1.0 for a in result.accuracies.values())
    assert all(0.0 <= v <= 2 * k for k, v in result.leak.items())
