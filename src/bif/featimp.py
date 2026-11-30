# """
# 1. removed vips data
# """
#
# __author__ = 'mijung'
#
# import os
# import sys
# import scipy
# import scipy.io
# import numpy as np
# import numpy.random as rn
# from sklearn.metrics import roc_curve,auc
# from sklearn import preprocessing
# import matplotlib.pyplot as plt
# import pickle
# import autodp
# from autodp import privacy_calibrator
# from models.nn_3hidden import FC, FC_net
# from itertools import combinations, chain
# import argparse
#
# import torch.nn as nn
# import torch.optim as optim
# import torch

# mvnrnd = rn.multivariate_normal
#
# import sys
# from data.tab_dataloader import load_adult, load_credit, load_adult_short
# from data.make_synthetic_datasets import generate_data
# from data.make_synthetic_datasets import generate_invase
# #from data.synthetic_data_loader import synthetic_data_loader
#
# For instancewise training one can do two things:

# 1. train the switch vector by backpropagation (the original way) and then finetune on one example (local training)
#  set training_local to True
#  set switch_nn to False

# 2. Train the switch network which outputs the switch parameters (phi) and feeds them on the classifier
# set switch_nn to True
# possibly set_hooks to False
# set training_local to False


# when adding a new dataset make sure the number of test samples is the same for min(y_test, 100000) takes y_pred


__author__ = "anom_m"

import argparse
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Gamma

from bif.checkpoints import resolve_g_checkpoint
from bif.evaluation_metrics import (
    binary_classification_metrics,
    compute_median_rank,
    ragged_array,
)
from bif.models.nn_3hidden import FC
from bif.models.switch_MLP import Model_switchlearning, Modelnn
from bif.paths import CHECKPOINTS_DIR, OUTPUTS_DIR
from bif.train_network import get_data
from bif.utils.logger import get_logger

logger = get_logger(__name__)

##################################################3
# ARGUMENTS


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    # general
    parser.add_argument(
        "--dataset",
        default="intrusion",
    )  # xor, orange_skin, nonlinear_additive, alternating, syn4, syn5, syn6, adult_short, credit, intrusion
    parser.add_argument("--load_dataset", default=1, type=int)
    parser.add_argument("--method", default="nn")
    parser.add_argument("--batch", default=200, type=int)
    parser.add_argument("--epochs", default=7, type=int)  # 7
    parser.add_argument("--lr", default=0.1, type=float)
    # for switch training
    parser.add_argument("--num_Dir_samples", default=30, type=int)
    parser.add_argument("--alpha", default=10, type=float)
    parser.add_argument("--point_estimate", default=1, type=int)
    parser.add_argument("--train", default=1, type=int)
    parser.add_argument("--test", default=1, type=int)
    # for instance wise training switch_nn=1, and 0 for global
    parser.add_argument("--switch_nn", default=1, type=int)
    parser.add_argument("--training_local", default=0, type=int)
    parser.add_argument("--local_training_iter", default=200, type=int)
    parser.add_argument("--set_hooks", default=1, type=int)
    parser.add_argument("--kl_term", default=0, type=int)

    parser.add_argument("--ktop_real", default=3, type=int)
    parser.add_argument("--runs_num", default=2, type=int)
    # parse
    args = parser.parse_args()
    return args


#######################
# LOSS


def loss_function(
    prediction: torch.Tensor,
    true_y: torch.Tensor,
    phi_cand: torch.Tensor,
    alpha_0: float | torch.Tensor,  # rebound to a Tensor inside
    hidden_dim: int | torch.Tensor,  # rebound to a Tensor inside
    how_many_samps: int,
    annealing_rate: float,
    method: str,
    kl_term: int,
    point_estimate: int,
    args: argparse.Namespace,
) -> torch.Tensor:
    if 1:
        if args.switch_nn:  # local explanations
            loss = nn.CrossEntropyLoss()
            if point_estimate:
                # mini_batch x [0,1] vs. mini_batch x [0,1] for BCE
                if args.batch == 1:
                    true_y = true_y.unsqueeze(0)
                BCE: torch.Tensor = loss(prediction, true_y)
            else:  # sampling
                # for each sample compute the loss with the same true_y, then take the mean of the losses
                # computing the crossnetropy term of the elbo
                BCE_mat = torch.zeros(
                    prediction.shape[1],
                )  # contains losses for each sample
                for ind in torch.arange(0, prediction.shape[1]):  # for each sample
                    # mini_batch x samples x [0,1] and for each sample mini_batch x [0,1]
                    y_pred = prediction[:, ind, :]  # get the prediction
                    BCE_mat[ind] = loss(
                        y_pred,
                        true_y,
                    )  # compute the loss for that sample
                BCE = torch.mean(BCE_mat)  # average the losses
            if kl_term:
                if point_estimate:
                    # KLD termaa
                    alpha_0 = torch.Tensor([alpha_0])
                    hidden_dim = torch.Tensor([hidden_dim])
                    trm1 = torch.lgamma(torch.sum(phi_cand)) - torch.lgamma(
                        hidden_dim * alpha_0,
                    )
                    trm2 = -torch.sum(
                        torch.lgamma(phi_cand),
                    ) + hidden_dim * torch.lgamma(alpha_0)
                    trm3 = torch.sum(
                        (phi_cand - alpha_0)
                        * (torch.digamma(phi_cand) - torch.digamma(torch.sum(phi_cand))),
                    )
                    KLD = trm1 + trm2 + trm3
                    return BCE + annealing_rate * KLD / how_many_samps
                else:  # sampling with kl
                    alpha_0 = torch.Tensor([alpha_0])
                    hidden_dim = torch.Tensor([hidden_dim])
                    batch = phi_cand.shape[0]
                    # KL_mat = torch.zeros(batch)
                    # for i in torch.arange(0,batch):
                    #     phi = phi_cand[i,:]
                    #     trm1 = torch.lgamma(torch.sum(phi)) - torch.lgamma(hidden_dim*alpha_0)
                    #     trm2 = - torch.sum(torch.lgamma(phi)) + hidden_dim*torch.lgamma(alpha_0)
                    #     trm3 = torch.sum((phi-alpha_0)*(torch.digamma(phi)-torch.digamma(torch.sum(phi))))
                    #
                    #     KL_mat[i] = trm1 + trm2 + trm3
                    #
                    trm1_mul = torch.lgamma(torch.sum(phi_cand, dim=1)) - torch.lgamma(
                        hidden_dim * alpha_0,
                    )
                    trm2_mul = -torch.sum(
                        torch.lgamma(phi_cand),
                        dim=1,
                    ) + hidden_dim * torch.lgamma(alpha_0)
                    trm3_mul = torch.sum(
                        (phi_cand - alpha_0)
                        * (
                            torch.digamma(phi_cand)
                            - torch.digamma(torch.sum(phi_cand, dim=1)).unsqueeze(dim=1)
                        ),
                        dim=1,
                    )
                    KL_mul = trm1_mul + trm2_mul + trm3_mul
                    KLD = torch.mean(KL_mul)
                    # return BCE + + annealing_rate * KLD / how_many_samps
                    return BCE + KLD / batch
            else:  # no kl term (both point estimate and sampling)
                return BCE
        else:  # global explanations (non- importance switch nn)
            loss = nn.CrossEntropyLoss()
            if point_estimate:
                if args.batch == 1:
                    true_y = true_y.unsqueeze(0)
                BCE = loss(prediction, true_y)
            else:  # sampling
                BCE_mat = torch.zeros(prediction.shape[1])
                for ind in torch.arange(0, prediction.shape[1]):
                    y_pred = prediction[:, ind, :]
                    BCE_mat[ind] = loss(y_pred, true_y)
                BCE = torch.mean(BCE_mat)
            if kl_term:
                # KLD term
                alpha_0 = torch.Tensor([alpha_0])
                hidden_dim = torch.Tensor([hidden_dim])
                trm1 = torch.lgamma(torch.sum(phi_cand)) - torch.lgamma(
                    hidden_dim * alpha_0,
                )
                trm2 = -torch.sum(torch.lgamma(phi_cand)) + hidden_dim * torch.lgamma(
                    alpha_0,
                )
                trm3 = torch.sum(
                    (phi_cand - alpha_0)
                    * (torch.digamma(phi_cand) - torch.digamma(torch.sum(phi_cand))),
                )
                KLD = trm1 + trm2 + trm3
                return BCE + +annealing_rate * KLD / how_many_samps
            else:  # no kl term (both point estimate and sampling)
                return BCE


def shuffle_data(
    y: np.ndarray,
    x: np.ndarray,
    how_many_samps: int,
    datatypes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    idx = np.random.permutation(how_many_samps)
    shuffled_y = y[idx]
    shuffled_x = x[idx, :]
    shuffled_datatypes = None if datatypes is None else datatypes[idx]
    return shuffled_y, shuffled_x, shuffled_datatypes


def seed_suffix(args: argparse.Namespace) -> str:
    seed = getattr(args, "seed", None)
    return "" if seed is None else f"_seed_{seed}"


def train_switches(
    args: argparse.Namespace,
    loaded_model: np.ndarray,
    X: np.ndarray,
    Xtst: np.ndarray,
    y: np.ndarray,
    ytst: np.ndarray,
    datatypes_tr: np.ndarray | None,
    datatypes_tst: np.ndarray | None,
) -> Path | str:
    output_num = 4 if args.dataset == "intrusion" else 2

    num_samples_tr, num_feat = X.shape
    mean_of_means = np.zeros(num_feat)
    num_repeat = 1  # repeating the entire experiment

    for repeat_idx in range(num_repeat):
        logger.info("repeat_idx: %s", repeat_idx)
        ####################
        # get combined model (g+switches, based on the choice of local or global feature selection) and load the model g, and train switches
        if not args.switch_nn:
            model: Modelnn | Model_switchlearning = Modelnn(
                num_feat,
                output_num,
                args.num_Dir_samples,
                args.batch,
                point_estimate=args.point_estimate,
            )
        else:
            model = Model_switchlearning(
                num_feat,
                output_num,
                args.num_Dir_samples,
                args.batch,
                point_estimate=args.point_estimate,
            )
        # load model g and freeze it
        model.load_state_dict(loaded_model[()][repeat_idx], strict=False)
        if args.set_hooks:
            # in case you use pre-trained classifier: freeze fc1, fc2 and fc4 of model g.
            # The paper's code registered `grad * 0` hooks on these weights and biases, so
            # autograd still computed their gradients over all batch * num_Dir_samples rows;
            # without requires_grad their grad stays None and Adam skips them, which gives the
            # same updates (see REFACTOR_PROBLEMS.md). BatchNorm (bn1, bn2) is not frozen and
            # keeps learning, as in the paper's code.
            for layer in (model.fc1, model.fc2, model.fc4):
                for p in layer.parameters():
                    p.requires_grad_(False)

        ############################################
        # perform training
        logger.info("Starting Switch Training")
        # optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        # optimizer = optim.Adadelta(model.parameters(), lr=args.lr, rho=0.9, eps=1e-06, weight_decay=0)
        how_many_epochs = args.epochs
        how_many_iter = int(num_samples_tr / args.batch)
        training_loss_per_epoch = np.zeros(how_many_epochs)
        annealing_steps = float(8000.0 * how_many_epochs)

        def beta_func(s: float, annealing_steps: float = annealing_steps) -> float:
            return min(s, annealing_steps) / annealing_steps

        yTrain, xTrain, _datatypesTrain = shuffle_data(
            y,
            X,
            num_samples_tr,
            datatypes_tr,
        )
        # loop over the dataset multiple times
        for epoch in range(how_many_epochs):
            running_loss = 0.0
            annealing_rate = beta_func(epoch)
            for i in range(how_many_iter):
                # get the inputs
                inputs = xTrain[i * args.batch : (i + 1) * args.batch, :]
                labels: np.ndarray | torch.Tensor = yTrain[i * args.batch : (i + 1) * args.batch]
                optimizer.zero_grad()
                # run the model
                outputs, phi_cand, S, _prephi, var_phi = model(
                    torch.Tensor(inputs),
                    args.batch,
                )  # the example shape 100,10,150
                # loss
                labels = torch.squeeze(torch.LongTensor(labels))
                loss = loss_function(
                    outputs,
                    labels,
                    phi_cand,
                    args.alpha,
                    num_feat,
                    num_samples_tr,
                    annealing_rate,
                    args.method,
                    args.kl_term,
                    args.point_estimate,
                    args,
                )
                loss.backward()  # type: ignore[no-untyped-call]  # torch's Tensor.backward is untyped
                optimizer.step()
                running_loss += loss.item()

                # log
                if i % how_many_iter == 0:
                    if args.switch_nn:  # instancewise, averaging over all the exmaples
                        logger.info("Local setting:")  # local
                        if args.point_estimate:
                            logger.debug("Mean over importance vectors batch: %s", S.mean(dim=0))
                        else:
                            logger.debug(
                                "Mean over batch and samples %s",
                                S.mean(dim=0).mean(dim=1),
                            )  # batch x feat x samtc
                    else:  # global (no switch nn)
                        logger.info("Global setting:")
                        if args.point_estimate:
                            logger.debug("One importance vector %s", S)
                            S_global_final = S
                        else:
                            logger.debug("Mean over samples %s", S.mean(dim=0))
                            logger.debug("%s", torch.argsort(S.mean(dim=0), descending=True))
                            S_global_final = S.mean(dim=0)
                        logger.debug("Variance: %s", var_phi)

            training_loss_per_epoch[epoch] = running_loss
            logger.info("epoch number is %s", epoch)
            logger.info("running loss is %s", running_loss)
            # if global save the rank
        if not args.switch_nn:
            switches_path: Path | str = (
                OUTPUTS_DIR
                / "rankings"
                / "global"
                / (
                    f"global_{args.dataset}_pointest_{args.point_estimate}_batch_{args.batch}_lr_{args.lr}_epochs_{args.epochs}_alpha_{args.alpha}{seed_suffix(args)}.pt"
                )
            )
            torch.save(S_global_final, switches_path)
            logger.info("Global switch saved to %s", switches_path)

        # logger.info('Finished global Training')

        if not args.switch_nn:
            estimated_params = list(model.parameters())
            """ posterior mean over the switches """
            # num_samps_for_switch
            phi_est = F.softplus(torch.Tensor(estimated_params[0]))
            logger.debug("estimated parameters are %s", phi_est.detach().numpy())
            logger.debug("-" * 20)
            # switch_parameter_mat[repeat_idx,:] = phi_est.detach().numpy()
            concentration_param = phi_est.view(-1, 1).repeat(1, 5000)
            # beta_param = torch.ones(self.hidden_dim,1).repeat(1,num_samps)
            beta_param = torch.ones(concentration_param.size())
            Gamma_obj = Gamma(concentration_param, beta_param)
            gamma_samps = Gamma_obj.rsample()
            Sstack = gamma_samps / torch.sum(gamma_samps, 0)
            avg_S = torch.mean(Sstack, 1)
            posterior_mean_switch = avg_S.detach().numpy()
            # posterior_mean_switch_mat[repeat_idx,:] = posterior_mean_switch
            logger.debug("estimated posterior mean of Switch is %s", posterior_mean_switch)
            mean_of_means += posterior_mean_switch
            # the whole model, switches and network
            switch_model_path = os.path.join(
                OUTPUTS_DIR / "checkpoints_bif",
                f"switches_{args.dataset}_batch_{args.batch}_lr_{args.lr}_epochs_{args.epochs}_alpha_{args.alpha}{seed_suffix(args)}.pt",
            )
            torch.save(model.state_dict(), switch_model_path)

        else:  # if switch_nn is true testing a single instance
            # the whole model, called switches_path, network to ge switches, too since its necessary for local setting
            switches_path = os.path.join(
                OUTPUTS_DIR / "checkpoints_bif",
                f"switches_{args.dataset}_batch_{args.batch}_lr_{args.lr}_epochs_{args.epochs}_alpha_{args.alpha}_samp_{args.num_Dir_samples}{seed_suffix(args)}.pt",
            )
            torch.save(model.state_dict(), switches_path)

    return switches_path


####
# testing

#####################
# FIRST MAKE A RUN TO GET LOCAL IMPORTANCE (FOR LOCAL)
# that is both for synthetic and real-world datasets


def test_get_switches(
    dataset: str,
    switch_nn: int,
    training_local: bool,
    output_num: int,
    X_test: np.ndarray,
    y_test: np.ndarray,
    datatypes_test: np.ndarray | None,
    args: argparse.Namespace,
    switch_model_path: str | Path | None = None,
) -> tuple[torch.Tensor, np.ndarray | None, np.ndarray | None, torch.Tensor]:
    # get data sample, x, y, and gt_features
    logger.info("dataset: %s", dataset)
    _, num_feat = X_test.shape
    if switch_model_path is None:
        path: str | Path = os.path.join(
            OUTPUTS_DIR / "checkpoints_bif",
            f"switches_{args.dataset}_batch_{args.batch}_lr_{args.lr}_epochs_{args.epochs}_alpha_{args.alpha}_samp_{args.num_Dir_samples}{seed_suffix(args)}.pt",
        )
    else:
        path = switch_model_path
    i = 0  # choose a sample
    batch = X_test.shape[0]  # entire test dataset
    inputs_test_samp: np.ndarray | torch.Tensor = X_test[
        i * batch : (i + 1) * batch, :
    ]  # (batch* feat_num)
    if dataset == "alternating" or "syn" in dataset:
        datatypes_test_samp: np.ndarray | None = datatypes_test[i * batch : (i + 1) * batch]  # type: ignore[index]  # datatypes_test is never None for "syn"/alternating datasets

    # choose global or local switch+model g
    if switch_nn:
        model: Model_switchlearning | Modelnn = Model_switchlearning(
            num_feat,
            output_num,
            args.num_Dir_samples,
            batch,
            point_estimate=args.point_estimate,
        )
    else:
        model = Modelnn(
            num_feat,
            output_num,
            args.num_Dir_samples,
            batch,
            point_estimate=args.point_estimate,
        )
    model.load_state_dict(torch.load(path), strict=False)
    logger.info("Model with importance network loaded from %s", path)
    ts = os.path.getmtime(path)
    logger.info("%s", datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M:%S"))

    # ground truth relevant features (used for synthtic data only)
    # relevant_features - indices
    # datatypes_test_samp - one-hot vector
    if "syn" in dataset:
        relevant_features = []
        for i in range(datatypes_test_samp.shape[0]):  # type: ignore[union-attr]  # datatypes_test_samp is never None for "syn" datasets
            relevant_features.append(np.where(datatypes_test_samp[i] > 0))  # type: ignore[index]  # datatypes_test_samp is never None for "syn" datasets
        datatypes_test_samp_arg: np.ndarray | None = ragged_array(relevant_features).squeeze(1)
    else:
        datatypes_test_samp_arg = None
        datatypes_test_samp = None

    # run the forward test on the original all features to get the S importance values
    inputs_test_samp = torch.Tensor(inputs_test_samp)
    model.eval()
    # Only S is needed (to rank the features), not the graph of g's activations over all
    # n_test * num_Dir_samples rows that autograd would keep until the end of the pass.
    # Same ops and RNG draws as with autograd, so S is bit-identical.
    with torch.no_grad():
        if isinstance(model, Model_switchlearning):
            # S comes from the importance network before model g, and g (no RNG, eval mode)
            # only produced outputs that were discarded: skip it, S and the RNG stay the same.
            _phi, S, _pre_phi = model.importance(inputs_test_samp)
        else:
            _outputs, _phi, S, _phi_est, _var_phi = model(inputs_test_samp, batch)
    torch.set_printoptions(profile="full")  # type: ignore[no-untyped-call]  # torch's set_printoptions is untyped

    return S, datatypes_test_samp_arg, datatypes_test_samp, inputs_test_samp


#########################3
# PRUNE AND TEST MODEL G ON SUBSET OF FEATURES

##################
# REAL DATASETS


def test_pruned(
    S: torch.Tensor,
    inputs_test_samp: torch.Tensor,
    ktop: int,
    model_g: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    args: argparse.Namespace,
) -> float:
    X_test_means = np.mean(X_test, 0)
    logger.debug("X_test_means: %s", X_test_means)

    output_num = 4 if args.dataset == "intrusion" else 2

    inputs_test_samp1 = inputs_test_samp.clone()
    (OUTPUTS_DIR / "rankings" / "local").mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "rankings" / "global").mkdir(parents=True, exist_ok=True)

    if args.switch_nn:  # local
        instance_best_features_ascending = np.argsort(S.detach().cpu().numpy(), axis=1)
        instance_unimportant_features = instance_best_features_ascending[
            :,
            :-ktop,
        ]  # (num_test_samples, num_features, num_dirichlet_samples)
    else:  # global
        instance_best_features_ascending = np.argsort(S.detach().cpu().numpy())
        instance_best_features_ascending = instance_best_features_ascending[:-ktop]
        instance_unimportant_features = np.tile(
            instance_best_features_ascending,
            (inputs_test_samp1.shape[0], 1),
        )
    logger.debug("unimportant features shape %s", instance_unimportant_features.shape)

    # run the test (forward pass) on the subset of features, which were selected, the rest is pruned/zeroed out/ mean
    for i, _data in enumerate(inputs_test_samp1):
        inputs_test_samp1[i, instance_unimportant_features[i]] = torch.Tensor(
            X_test_means[instance_unimportant_features[i]],
        )
        # inputs_test_samp1[i, instance_unimportant_features[i]] = 0

    _, feature_num = X_test.shape
    input_num = feature_num
    model = FC(input_num, output_num)
    LR_model = np.load(model_g, allow_pickle=True)
    model.load_state_dict(LR_model[()][0], strict=False)
    # run the original model g on the pruned features
    y_pred = model(torch.Tensor(inputs_test_samp1))
    y_pred = torch.argmax(y_pred, dim=1)

    accuracy: float = np.sum(
        np.round(y_pred.detach().cpu().numpy().flatten()) == y_test,
    ) / len(y_test)
    logger.info("model g test accuracy top-%s features: %s", ktop, accuracy)

    return accuracy


# k of `test_pruned_syn` for each synthetic dataset. The true features of the xor, orange_skin,
# nonlinear_additive and subtract datasets are the first k features of every instance; syn4-6
# have a ground truth per instance (their datatypes), and their k is not used by the MCC.
MCC_K = {
    "xor": 2,
    "subtract": 2,
    "xor_mean5": 2,
    "orange_skin": 4,
    "orange_skin_mean5": 4,
    "nonlinear_additive": 4,
    "alternating": 5,
    "syn4": 7,
    "syn4_mean5": 7,
    "syn5": 9,
    "syn6": 9,
}


def test_pruned_syn(
    S: torch.Tensor,
    args: argparse.Namespace,
    X_test: np.ndarray,
    ytst: np.ndarray,
    datatypes_tst: np.ndarray | None,
    datatypes_test_samp_arg: np.ndarray | None,
    synthetic: list[str],
) -> float:
    k = MCC_K[args.dataset]

    if args.switch_nn:
        # if not args.point_estimate:
        #     S = S.mean(dim=2)

        median_ranks = compute_median_rank(S, k, args.dataset, datatypes_test_samp_arg)
        mean_median_ranks = np.mean(median_ranks)
        # if not args.point_estimate:
        #    S=S.mean(dim=1)
        batch = 2000

        tpr, fdr, mcc = binary_classification_metrics(
            S,
            k,
            args.dataset,
            batch,
            datatypes_test_samp_arg,
            args.switch_nn,
        )
        logger.info("mean median rank %s", mean_median_ranks)
        logger.info("mcc: %s", mcc)
    else:
        if args.dataset in synthetic:
            batch = 2000
            # if not args.point_estimate:
            #    S = S.mean(dim=0)

            S = np.tile(S.detach().cpu().numpy(), (2000, 1))  # type: ignore[assignment]  # S is rebound from Tensor to ndarray; metrics accept both
            logger.debug("S[0:5]: %s", S[0:5])

            tpr, fdr, mcc = binary_classification_metrics(
                S,
                k,
                args.dataset,
                batch,
                datatypes_test_samp_arg,
                True,
            )

            logger.info("tpr: %s, fdr: %s", tpr, fdr)
            logger.info("mcc: %s", mcc)
        else:  # real datasets, no tpr, fdr, mcc can be calculated
            tpr, fdr = -1, -1

    return mcc


#######################################################
# MAIN


def main(args: argparse.Namespace, output_num: int) -> list[float] | None:  # type: ignore[return]  # falls through (returns None) when args.test is false
    torch.set_printoptions(precision=4, sci_mode=False)  # type: ignore[no-untyped-call]  # torch's set_printoptions is untyped
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "checkpoints_bif").mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "rankings" / "global").mkdir(parents=True, exist_ok=True)

    ###########################################33
    # LOAD DATA

    synthetic = [
        "xor",
        "xor_mean5",
        "orange_skin",
        "orange_skin_mean5",
        "nonlinear_additive",
        "alternating",
        "syn4",
        "syn4_mean5",
        "syn5",
        "syn6",
    ]

    (
        X,
        X_test,
        y,
        ytst,
        _x_tot,
        _y_tot,
        datatypes_tr,
        datatypes_tst,
        _datatypes_tst_num_relevantfeatures,
    ) = get_data(args, synthetic)

    # global X_test_means
    # X_test_means = np.mean(X_test, 0)

    #######################################################
    # VARIATIONAL INFERENCE PARAMS TO LEARN IMPORTANCE SWITCH

    #####################################
    # load pretrained model g for the switch model
    found = resolve_g_checkpoint(args.dataset, args.method)
    if found is None:
        sys.exit(f"No model g checkpoint for {args.dataset} in {CHECKPOINTS_DIR}")
    model_g = str(found)
    loaded_model = np.load(model_g, allow_pickle=True)
    logger.info("Loaded: %s", model_g)
    (OUTPUTS_DIR / "weights").mkdir(parents=True, exist_ok=True)

    # train mode
    switch_path = None
    if args.train:
        switch_path = train_switches(
            args,
            loaded_model,
            X,
            X_test,
            y,
            ytst,
            datatypes_tr,
            datatypes_tst,
        )

    ####################################3
    # TEST

    if args.test:
        logger.info("Testing:")

        if args.switch_nn:
            # getting lcaol switches from the importance net
            S, datatypes_test_samp_arg, _datatypes_test_samp_onehot, inputs_test_samp = (
                test_get_switches(
                    args.dataset,
                    args.switch_nn,
                    False,
                    output_num,
                    X_test,
                    ytst,
                    datatypes_tst,
                    args,
                    switch_path,
                )
            )
            logger.info("Got local switches from the importance network")
            if not args.point_estimate:
                S = torch.mean(S, axis=2)  # type: ignore[call-overload]  # torch accepts the numpy-style axis alias at runtime
        else:  # get global switches
            S = torch.load(
                OUTPUTS_DIR
                / "rankings"
                / "global"
                / f"global_{args.dataset}_pointest_{args.point_estimate}_batch_{args.batch}_lr_{args.lr}_epochs_{args.epochs}.pt",
            )
            logger.debug("Switch global loaded: %s", S)
            # S = S.unsqueeze(0).repeat(X_test.shape[0],1)
            inputs_test_samp = torch.Tensor(X_test)
            datatypes_test_samp_arg = None

            # testing the local switches
        synthetic = [
            "xor",
            "xor_mean5",
            "orange_skin",
            "orange_skin_mean5",
            "nonlinear_additive",
            "alternating",
            "syn4",
            "syn4_mean5",
            "syn5",
            "syn6",
        ]
        if args.dataset in synthetic:
            accuracy = test_pruned_syn(
                S,
                args,
                X_test,
                ytst,
                datatypes_tst,
                datatypes_test_samp_arg,
                synthetic,
            )
        else:
            accuracy = test_pruned(
                S,
                inputs_test_samp,
                args.ktop_real,
                model_g,
                X_test,
                ytst,
                args,
            )

        logger.info("Tested on the subset of features chosen for each instance")

        return [accuracy]

    else:
        logger.info("Please test the global setting in train_network.py")

        #######################################
        # EVALUATION FOR SYNTHETIC DATASETS
        # we look here only on the local feature choice

    # logger.info('estimated posterior mean of Switch is %s', estimated_Switch)

    # f = plt.figure(2)
    # plt.plot(np.arange(0, hidden_dim), trueSwitch, 'ko')
    # plt.errorbar(np.arange(0, hidden_dim), posterior_mean_switch, yerr=posterior_std_switch, fmt='ro')
    # # plt.plot(estimated_Switch, 'ro')
    # # plt.plot(posterior_mean_switch, 'ro')
    # plt.title('true Switch (black) vs estimated Switch (red)')
    # plt.show()

    # fig_title =
    # f.savefig("plots/posterior_mean_switch_without_sampling_hidden_dim_500_epoch_400.pdf")
    # f.savefig("plots/posterior_mean_switch_with_sampling_hidden_dim_500_epoch_400.pdf")
    # f.savefig("plots/posterior_mean_switch_with_sampling_hidden_dim_20_epoch_400.pdf")


if __name__ == "__main__":
    args = get_args()
    logger.debug("args: %s", args)

    if "syn" in args.dataset and not args.switch_nn:
        sys.exit("Please use local setting to test alternating datasets")

    output_num = 4 if args.dataset == "intrusion" else 2

    runs = args.runs_num

    tprs, fdrs, Ss = [], [], []
    for i in range(runs):
        logger.info("Run: %s", i)
        vals = main(args, output_num)

        if vals is None:
            logger.info("no local values returned")
            continue

        if len(vals) == 3:  # synthetic
            tpr = vals[0]
            fdr = vals[1]
            S = vals[2]
            tprs.append(tpr)
            fdrs.append(fdr)
            Ss.append(S.mean(dim=0).detach().numpy())  # type: ignore[attr-defined]  # dead branch: main only returns [accuracy]; see REFACTOR_PROBLEMS.md
        elif len(vals) == 1:  # real
            acc = vals[0]
            tprs.append(acc)

    logger.info("*" * 20)
    if len(vals) == 3:  # type: ignore[arg-type]  # vals is None if the last run returned None; see REFACTOR_PROBLEMS.md
        S_average = np.round(np.mean(Ss, axis=0), 3)
        S_average_nums = np.argsort(S_average)[::-1]
        logger.info(
            "tpr mean %s, fdr mean: %s, tpr std %s, fdr_std %s, S_testmean: %s, S_args: %s",
            np.mean(tprs),
            np.mean(fdrs),
            np.std(tprs),
            np.std(fdrs),
            S_average,
            S_average_nums,
        )
        logger.info("%s", ",".join([str(a) for a in S_average_nums]))

    if len(vals) == 1:  # type: ignore[arg-type]  # vals is None if the last run returned None; see REFACTOR_PROBLEMS.md
        logger.info("final acc mean %s", np.mean(tprs))
        logger.info("final acc std %s", np.std(tprs))
        logger.info(
            "dataset %s, ktop_real %s lr %s, it %s, batch %s",
            args.dataset,
            args.ktop_real,
            args.lr,
            args.epochs,
            args.batch,
        )

    logger.info("********END")
