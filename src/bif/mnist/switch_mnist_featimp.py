"""
Test learning feature importance under DP and non-DP models
"""

__author__ = "anon_m"

import argparse

import matplotlib
import numpy as np

# import matplotlib.pyplot as plt
# import torch.nn as nn
# from torch.nn.parameter import Parameter
# import sys
import torch as pt
import torch.nn as nn
import torch.nn.functional as nnf
import torch.optim as optim
from torch.utils.data import DataLoader

from bif.mnist.importance_networks import build_network, cost

# from data.tab_dataloader import load_cervical, load_adult, load_credit
# from switch_model_wrapper import SwitchWrapper, loss_function, MnistNet
from bif.mnist.switch_model_wrapper import (
    BigBinarizedMnistNet,
    BigMnistPatchSelector,
    BinarizedMnistNet,
    MnistPatchSelector,
    SwitchNetWrapper,
)

matplotlib.use("Agg")  # to plot without Xserver
from bif.mnist.mnist_posthoc_accuracy_eval import test_posthoc_acc
from bif.mnist.mnist_utils import (
    hard_select_data,
    hard_select_patches,
    load_two_label_mnist_data,
    make_select_loader,
    switch_select_data,
    train_classifier,
)
from bif.utils.logger import get_logger
from bif.utils.seed import set_seed

logger = get_logger(__name__)


# def global_switch_eval(model, point_estimate, ar):
#   estimated_params = list(model.selector_params())
#   phi_est = nnf.softplus(pt.Tensor(estimated_params[0]))
#
#   if point_estimate:
#     posterior_mean_switch = phi_est / pt.sum(phi_est)
#     posterior_mean_switch = posterior_mean_switch.detach().numpy()
#
#   else:
#     switch_parameter_mat = phi_est.detach().numpy()
#
#     concentration_param = phi_est.view(-1, 1).repeat(1, 5000)
#     # beta_param = pt.ones(self.hidden_dim,1).repeat(1,num_samps)
#     beta_param = pt.ones(concentration_param.size())
#     gamma_obj = Gamma(concentration_param, beta_param)
#     gamma_samps = gamma_obj.rsample()
#     s_stack = gamma_samps / pt.sum(gamma_samps, 0)
#     avg_s = pt.mean(s_stack, 1)
#     # std_s = pt.std(s_stack, 1)
#     posterior_mean_switch = avg_s.detach().numpy()
#
#     save_file_phi = f'weights/{ar.dataset}_switch_parameter '
#     np.save(save_file_phi, switch_parameter_mat)
#
#   kl_str = '' if not ar.KL_reg else f'_alpha{ar.alpha_0}'
#   vis_save_file = f'weights/{ar.dataset}_switch_vis_label{ar.selected_label}_lr{ar.lr}{kl_str}'
#   plot_switches(posterior_mean_switch, posterior_mean_switch.shape[0], 1, vis_save_file)
#
#   # save_file = 'weights/%s_switch_posterior_mean' % dataset + str(int(iter_sigmas[k]))
#   # save_file_phi = 'weights/%s_switch_parameter' % dataset + str(int(iter_sigmas[k]))
#   # save_file = f'weights/{ar.dataset}_switch_posterior_mean'


def train_selector(
    model: SwitchNetWrapper,
    train_loader: DataLoader[tuple[pt.Tensor, pt.Tensor]],
    epochs: int,
    lr: float,
    device: pt.device,
) -> list[float]:
    """Train the selector only (point estimate, no KL); returns the summed loss of every epoch."""
    # , point_estimate, n_switch_samples, alpha_0, n_features, n_data, KL_reg):
    optimizer = optim.Adam(model.selector_params(), lr=lr)
    training_loss_per_epoch = np.zeros(epochs)
    # annealing_steps = float(8000. * epochs)

    # def beta_func(s):
    #   return min(s, annealing_steps) / annealing_steps

    for epoch in range(epochs):  # loop over the dataset multiple times
        running_loss = 0.0

        # annealing_rate = beta_func(epoch)

        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            # zero the parameter gradients
            optimizer.zero_grad()
            # forward + backward + optimize
            outputs, _phi_cand = model(x_batch)  # 100,10,150

            loss = nnf.binary_cross_entropy_with_logits(outputs, y_batch)
            # loss = loss_function(outputs, labels, phi_cand, alpha_0, n_features, n_data, annealing_rate, KL_reg)
            loss.backward()  # type: ignore[no-untyped-call]  # torch's Tensor.backward is untyped
            optimizer.step()

            # print statistics
            running_loss += loss.item()

        # training_loss_per_epoch[epoch] = running_loss/how_many_samps
        training_loss_per_epoch[epoch] = running_loss
        logger.info("Epoch %s Loss %s", epoch, running_loss)
    return [float(v) for v in training_loss_per_epoch]


def local_switch_eval(
    selector: nn.Module,
    test_loader: DataLoader[tuple[pt.Tensor, pt.Tensor]],
    label_a: int,
    label_b: int,
    select_k: str,
    device: pt.device,
    use_cuda: bool,
    test_batch_size: int,
    tie_break: bool = False,
) -> list[float]:
    """Post-hoc accuracies for each k in `select_k` (comma-separated); also logged."""
    x_ts, y_ts, ts_selection, _phis = switch_select_data(selector, test_loader, device)
    accs: list[float] = []

    if "," in select_k:
        selected_ks = [int(k) for k in select_k.split(",")]
        accs = posthoc_accuracies(
            x_ts,
            y_ts,
            ts_selection,
            selected_ks,
            label_a,
            label_b,
            device,
            use_cuda,
            test_batch_size,
            tie_break=tie_break,
        )
        logger.info("accuracies: %s", accs)
        return accs
    elif select_k == "mode":
        pass
        # modes =
        # # x_ts_select = hard_select_data(x_ts, ts_selection, k=k)
        # select_test_loader = make_select_loader(x_ts_select, y_ts, False, test_batch_size, use_cuda)
        # acc = test_posthoc_acc(label_a, label_b, select_test_loader, device)
        # accs.append(acc)
        return accs
    else:
        raise ValueError


def posthoc_accuracies(
    x: np.ndarray,
    y: np.ndarray,
    selection: np.ndarray,
    ks: list[int],
    label_a: int,
    label_b: int,
    device: pt.device,
    use_cuda: bool,
    test_batch_size: int,
    tie_break: bool = False,
) -> list[float]:
    """Accuracy of the stored post-hoc classifier on `x` with only the top k patches kept.

    `tie_break` keeps exactly k patches when patch scores tie (`hard_select_patches`); without it
    the paper's `hard_select_data` asserts there is no tie, as the paper path always has.
    """
    accs: list[float] = []
    for k in ks:
        logger.info("eval at k = %s", k)
        if tie_break:
            x_select = hard_select_patches(x, selection, k)
        else:
            x_select = hard_select_data(x, selection, k=k)
        select_loader = make_select_loader(x_select, y, False, test_batch_size, use_cuda)
        accs.append(test_posthoc_acc(label_a, label_b, select_loader, device))
    return accs


PAPER_NETWORK = "mlp-paper"


def importance_network_name(name: str) -> str:
    """argparse type: a candidate name, rejected with the list of names before anything runs."""
    try:
        cost(name)  # validates the name without building a model or drawing random numbers
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    return name


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test-batch-size", type=int, default=1000)
    parser.add_argument("--classifier-epochs", type=int, default=10)
    parser.add_argument("--switch-epochs", type=int, default=10)
    parser.add_argument("--classifier-lr", type=float, default=1e-4)
    parser.add_argument("--switch-lr", type=float, default=3e-3)
    parser.add_argument("--no-cuda", action="store_true", default=False)
    parser.add_argument("--dataset", type=str, default="mnist")
    parser.add_argument("--label-a", type=int, default=3)
    parser.add_argument("--label-b", type=int, default=8)
    parser.add_argument("--select-k", type=str, default="1,2,3,4,5")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--big-classifier", action="store_true", default=True)
    parser.add_argument("--big-selector", action="store_true", default=True)
    parser.add_argument(
        "--importance-network",
        type=importance_network_name,
        default=PAPER_NETWORK,
        help=f"importance network (bif.mnist.importance_networks); the default {PAPER_NETWORK} "
        "is the paper's selector, chosen by --big-selector as before",
    )
    # parser.add_argument("--freeze-classifier", default=True)
    # parser.add_argument("--patch-selection", default=True)
    return parser


def parse_args() -> argparse.Namespace:
    return make_parser().parse_args()


def do_featimp_exp(ar: argparse.Namespace) -> list[float]:
    cost(ar.importance_network)  # an unknown name fails here, before data or models
    use_cuda = not ar.no_cuda and pt.cuda.is_available()
    device = pt.device("cuda" if use_cuda else "cpu")
    # train_loader, test_loader = load_mnist_data(use_cuda, ar.batch_size, ar.test_batch_size)
    train_loader, test_loader = load_two_label_mnist_data(
        use_cuda, ar.batch_size, ar.test_batch_size, label_a=ar.label_a, label_b=ar.label_b
    )
    # unpack data

    classifier = (
        BigBinarizedMnistNet().to(device) if ar.big_classifier else BinarizedMnistNet().to(device)
    )
    # created where the paper creates its selector, so the default path draws the same RNG
    selector: nn.Module
    if ar.importance_network == PAPER_NETWORK:
        selector = (
            BigMnistPatchSelector().to(device)
            if ar.big_selector
            else MnistPatchSelector().to(device)
        )
    else:
        selector = build_network(ar.importance_network).to(device)

    # classifier.load_state_dict(pt.load(f'models/{ar.dataset}_nn_ep4.pt'))
    train_classifier(
        classifier, train_loader, test_loader, ar.classifier_epochs, ar.classifier_lr, device
    )
    logger.info("Finished Training Classifier")

    model = SwitchNetWrapper(selector, classifier).to(device)

    train_selector(model, train_loader, ar.switch_epochs, ar.switch_lr, device)
    logger.info("Finished Training Selector")
    return local_switch_eval(
        selector,
        test_loader,
        ar.label_a,
        ar.label_b,
        ar.select_k,
        device,
        use_cuda,
        ar.test_batch_size,
        tie_break=ar.importance_network != PAPER_NETWORK,
    )


def main() -> None:
    ar = parse_args()
    set_seed(ar.seed)

    do_featimp_exp(ar)


if __name__ == "__main__":
    main()

    # S1: [0.7278225806451613, 0.9667338709677419, 0.9798387096774194, 0.9838709677419355, 0.9803427419354839]
    # S2: [0.7928427419354839, 0.9430443548387096, 0.9692540322580645, 0.9742943548387096, 0.9813508064516129]
    # S3: [0.8321572580645161, 0.9808467741935484, 0.9838709677419355, 0.9868951612903226, 0.9879032258064516]
    # S4: [0.7918346774193549, 0.9027217741935484, 0.9637096774193549, 0.9788306451612904, 0.9768145161290323]
    # S5: [0.7963709677419355, 0.8921370967741935, 0.9707661290322581, 0.9788306451612904, 0.9828629032258065]

    # k1_res = [0.7278225806451613, 0.7928427419354839, 0.8321572580645161, 0.7918346774193549, 0.7963709677419355]
    # k2_res = [0.9667338709677419, 0.9430443548387096, 0.9808467741935484, 0.9027217741935484, 0.8921370967741935]
    # k3_res = [0.9798387096774194, 0.9692540322580645, 0.9838709677419355, 0.9637096774193549, 0.9707661290322581]
    # k4_res = [0.9838709677419355, 0.9742943548387096, 0.9868951612903226, 0.9788306451612904, 0.9788306451612904]
    # k5_res = [0.9803427419354839, 0.9813508064516129, 0.9879032258064516, 0.9768145161290323, 0.9828629032258065]
    #
    # k1_avg = sum(k1_res) / 5
    # k2_avg = sum(k2_res) / 5
    # k3_avg = sum(k3_res) / 5
    # k4_avg = sum(k4_res) / 5
    # k5_avg = sum(k5_res) / 5
