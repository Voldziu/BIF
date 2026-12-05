"""Dirichlet switches of the sampling variants when phi reaches 0 (sampling without KL)."""

import pytest
import torch
from torch.distributions import Gamma

from bif.models.switch_MLP import Model_switchlearning, Modelnn, dirichlet_switches

TINY = torch.finfo(torch.float32).tiny  # the smallest normal float32, about 1.2e-38


def test_torch_clamps_gamma_draws_of_zero_concentration() -> None:
    """The torch behaviour (2.14.1, CPU) that `dirichlet_switches` corrects."""
    with pytest.raises(ValueError, match="concentration"):  # validated by default since torch 1.8
        Gamma(torch.zeros(2), torch.ones(2))
    concentration = torch.tensor([0.0, float("nan")], requires_grad=True)
    draws = Gamma(concentration, torch.ones(2), validate_args=False).rsample()
    # Gamma(0) is the point mass at 0 and Gamma(NaN) has no draw, yet both give the clamp value
    assert draws.tolist() == [TINY, TINY]
    (grad,) = torch.autograd.grad(draws[0], concentration)
    assert grad[0] == float("inf")  # a training step with phi = 0 gets non-finite gradients


def test_zero_phi_gives_zero_switches() -> None:
    phi = torch.tensor([[0.0, 1.0, 2.0], [0.5, 0.0, 0.0]])
    S = dirichlet_switches(phi, 5)
    assert S.shape == (2, 3, 5)
    assert torch.isfinite(S).all()
    assert (S[0, 0] == 0).all() and (S[1, 1:] == 0).all() and (S[1, 0] == 1).all()
    torch.testing.assert_close(S.sum(dim=1), torch.ones(2, 5))


def test_instance_without_positive_phi_gets_nan_switches() -> None:
    phi = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [float("nan")] * 3])
    S = dirichlet_switches(phi, 4)
    assert torch.isnan(S[0]).all()  # 0/0, not a uniform 1/3 from the clamped draws
    assert torch.isfinite(S[1]).all()
    assert torch.isnan(S[2]).all()  # NaN phi (weights turned NaN) is not a valid S either


def paper_switches(phi: torch.Tensor, num_samps: int) -> torch.Tensor:
    """S of `Model_switchlearning.importance` before the guard (validated Gamma)."""
    concentration_param = phi[:, :, None].expand(-1, -1, num_samps)
    beta_param = torch.ones_like(concentration_param)
    gamma_samps = Gamma(concentration_param, beta_param).rsample()
    return gamma_samps / torch.sum(gamma_samps, 1, keepdim=True)


def test_positive_phi_gives_the_switches_of_the_paper_code() -> None:
    """With phi > 0 S and its gradient are bit-identical to the code before the guard."""
    phi = torch.rand(6, 11) * 3 + 1e-3
    phi[0, 0], phi[1, 5] = 1e-30, 50.0
    weights = torch.randn(6, 11, 7)
    grads, switches = [], []
    for f in (dirichlet_switches, paper_switches):
        p = phi.clone().requires_grad_()
        torch.manual_seed(3)
        S = f(p, 7)
        (grad,) = torch.autograd.grad((S * weights).sum(), p)
        switches.append(S.detach())
        grads.append(grad)
    assert torch.equal(switches[0], switches[1])
    assert torch.equal(grads[0], grads[1])


def kill_features(model: Model_switchlearning, features: range) -> None:
    """softplus(-1e4) underflows: phi of these features is exactly 0 for every instance."""
    with torch.no_grad():
        for j in features:
            model.phi_fc3.weight[j].zero_()
            model.phi_fc3.bias[j] = -1e4


def test_importance_network_with_zero_phi() -> None:
    torch.manual_seed(0)
    model = Model_switchlearning(11, 2, 5, 8, point_estimate=0)
    x = torch.randn(8, 11)
    kill_features(model, range(1))
    phi, S, _ = model.importance(x)  # no Gamma argument error
    assert (phi[:, 0] == 0).all() and (phi[:, 1:] > 0).all()
    assert torch.isfinite(S).all() and (S[:, 0] == 0).all()
    kill_features(model, range(11))
    _, S, _ = model.importance(x)
    assert torch.isnan(S).all()


def test_global_sampling_with_zero_phi() -> None:
    torch.manual_seed(0)
    model = Modelnn(11, 2, 5, 8, point_estimate=0)
    with torch.no_grad():
        model.parameter[0] = -1e4
    _, phi, S, _, _ = model(torch.randn(8, 11), 8)  # no Gamma argument error
    assert phi[0] == 0
    # Modelnn keeps the clamped draw: feature 0 gets a tiny S, not 0
    assert torch.isfinite(S).all() and (S[:, 0] < 1e-30).all()
