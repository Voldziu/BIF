"""
1. removed vips data
2.
"""

__author__ = "mijung"

import argparse
import json
import os
import pickle
import sys
from collections.abc import Callable, Iterable
from itertools import chain, combinations
from pathlib import Path
from typing import Any

import numpy as np
import numpy.random as rn
import torch
import torch.nn as nn
import torch.optim as optim

# from autodp import privacy_calibrator
from sklearn.metrics import matthews_corrcoef

from bif.checkpoints import resolve_g_checkpoint
from bif.data.make_synthetic_datasets import generate_data, generate_invase
from bif.data.synthetic_data_loader import synthetic_data_loader
from bif.data.tab_dataloader import load_adult_short, load_credit, load_intrusion
from bif.models.nn_3hidden import FC, FC_net
from bif.paths import CHECKPOINTS_DIR, DATA_DIR, EXPERIMENTS_DIR, OUTPUTS_DIR
from bif.utils.logger import get_logger
from bif.utils.seed import set_seed

logger = get_logger(__name__)

mvnrnd = rn.multivariate_normal

# dataset name -> (generator, generator datatype, save path, whether datatypes are saved)
SYNTHETIC_GENERATORS: dict[
    str,
    tuple[
        Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray | None]],
        str,
        Path,
        bool,
    ],
] = {
    "xor": (generate_data, "XOR", DATA_DIR / "synthetic/XOR/dataset_XOR.npy", False),
    "subtract": (
        generate_data,
        "subtract",
        DATA_DIR / "synthetic/subtract/dataset_subtract.npy",
        False,
    ),
    "xor_mean5": (
        generate_data,
        "XOR_mean5",
        DATA_DIR / "synthetic/XOR/dataset_XOR_mean5.npy",
        False,
    ),
    "orange_skin": (
        generate_data,
        "orange_skin",
        DATA_DIR / "synthetic/orange_skin/dataset_orange_skin.npy",
        False,
    ),
    "orange_skin_mean5": (
        generate_data,
        "orange_skin_mean5",
        DATA_DIR / "synthetic/orange_skin/dataset_orange_skin_mean5.npy",
        False,
    ),
    "nonlinear_additive": (
        generate_data,
        "nonlinear_additive",
        DATA_DIR / "synthetic/nonlinear_additive/dataset_nonlinear_additive.npy",
        False,
    ),
    # the instance depends on 5 features
    "alternating": (
        generate_data,
        "alternating",
        DATA_DIR / "synthetic/alternating/dataset_alternating.npy",
        True,
    ),
    # the instant depends only on 1 feature, all other features for all the instances in the dataset are either 1 or 0
    "syn4": (
        generate_invase,
        "syn4",
        DATA_DIR / "synthetic/invase/dataset_syn4.npy",
        True,
    ),
    "syn4_mean5": (
        generate_invase,
        "syn4",
        DATA_DIR / "synthetic/invase/dataset_syn4_mean5.npy",
        True,
    ),
    "syn5": (
        generate_invase,
        "syn5",
        DATA_DIR / "synthetic/invase/dataset_syn5.npy",
        True,
    ),
    "syn6": (
        generate_invase,
        "syn6",
        DATA_DIR / "synthetic/invase/dataset_syn6.npy",
        True,
    ),
    "total": (
        generate_invase,
        "total",
        DATA_DIR / "synthetic/qtip/dataset_total.npy",
        True,
    ),
}


def get_args() -> argparse.Namespace:
    ###############
    # GET ARGS

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="xor",
        choices=[
            "xor",
            "orange_skin",
            "nonlinear_additive",
            "syn4",
            "syn5",
            "syn6",
            "credit",
            "adult_short",
            "intrusion",
        ],
    )
    parser.add_argument("--load_dataset", default=1, type=int)
    parser.add_argument("--mode", default="train")  # test, train
    parser.add_argument("--testtype", default="local")  # global, local
    parser.add_argument("--prune", default=1, type=int)  # tests the subset of features
    parser.add_argument("--ktop", default=5, type=int)
    parser.add_argument("--met", default=4, type=int)  # 0-bif,  1-shap, 2-invase 3-l2x 4-lime
    parser.add_argument("--train_epochs", default=50, type=int)  # 500
    parser.add_argument("--method", default="nn")
    parser.add_argument("--which_net", default="FC")
    parser.add_argument("--seed", default=None, type=int)
    args = parser.parse_args()
    rnd_num = 0
    rn.seed(rnd_num)
    logger.debug("args: %s", args)
    return args


def get_data(
    args: argparse.Namespace, synthetic: list[str]
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Train and test split of `args.dataset` (with the true features of "syn" datasets).

    With `args.split == "val"` (a hyperparameter of `bif-reproduce`, absent from the CLI) the
    test set is not used: after the usual split the first 80% of the training part are the
    training set and its last 20% the test set (6400 / 1600 rows for synthetic data), together
    with their `datatypes`. Without `split` the split is the one of the paper's code.
    """
    #######################
    # GET DATA

    def save_dataset(path: Path, dataset: dict[str, np.ndarray | None]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, dataset)  # type: ignore[arg-type]  # np.save pickles the arbitrary dict as an object array

    real_datasets = ["adult_short", "intrusion", "credit"]
    split = getattr(args, "split", None)
    if split not in (None, "val"):
        raise ValueError(f"unknown split {split!r}; the only one is 'val'")
    if split == "val" and args.dataset in real_datasets:
        raise ValueError(f"the validation split is defined for synthetic data, not {args.dataset}")
    # for synthetic we just return the total data (train and test) and divide later
    # for real ones we have fixed train and test, so we distinguish Xtst (real) and X_test (synth), etc.
    if args.load_dataset and (
        # the stray leading quote (kept from the original code) makes this check always False
        os.path.isfile(f"'{DATA_DIR}/synthetic/{args.dataset}/dataset_{args.dataset}.npy")
        or args.dataset in real_datasets
    ):
        if args.dataset in synthetic:
            x_tot, y_tot, datatypes = synthetic_data_loader(args.dataset)
        else:  # not synthetic
            if args.dataset == "credit":
                X_train, y_train, X_test, y_test = load_credit()
                x_tot = np.concatenate([X_train, X_test])
                y_tot = np.concatenate([y_train, y_test])
            if args.dataset == "intrusion":
                X_train, y_train, X_test, y_test = load_intrusion()
                x_tot = np.concatenate([X_train, X_test])
                y_tot = np.concatenate([y_train, y_test])
            elif args.dataset == "adult":
                filename = DATA_DIR / "adult" / "adult.p"
                with open(filename, "rb") as f:
                    u = pickle._Unpickler(f)
                    u.encoding = "latin1"  # type: ignore[attr-defined]  # typeshed's pickle._Unpickler lacks the encoding attribute
                    data = u.load()
                    y_tot, x_tot = data
            elif args.dataset == "adult_short":
                X_train, y_train, X_test, y_test = load_adult_short()
                x_tot = np.concatenate([X_train, X_test])
                y_tot = np.concatenate([y_train, y_test])
    else:
        generator, datatype, path, save_datatypes = SYNTHETIC_GENERATORS[args.dataset]
        x_tot, y_tot, datatypes = generator(10000, datatype)
        y_tot = np.argmax(y_tot, axis=1)
        dataset_tosave: dict[str, np.ndarray | None] = {"x": x_tot, "y": y_tot}
        if save_datatypes:
            dataset_tosave["datatypes"] = datatypes
        save_dataset(path, dataset_tosave)

    ####################################
    # define essential quantities

    N_tot, _d = x_tot.shape
    training_data_por = 0.8
    N = int(training_data_por * N_tot)

    # at every repeat, we reshuffle data
    rand_perm_nums = np.random.permutation(N_tot)

    # train and test data
    X = x_tot[rand_perm_nums[0:N], :]
    y = y_tot[rand_perm_nums[0:N]]
    Xtst = x_tot[rand_perm_nums[N:], :]
    ytst = y_tot[rand_perm_nums[N:]]
    if "syn" in args.dataset:
        datatypes_tr = datatypes[rand_perm_nums[0:N]]  # type: ignore[index]  # datatypes is never None for "syn" datasets
        datatypes_tst = datatypes[rand_perm_nums[N:]]  # type: ignore[index]  # datatypes is never None for "syn" datasets
        datatypes_tst_num_relevantfeatures = np.sum(datatypes_tst, axis=1)
    else:
        datatypes_tr, datatypes_tst, datatypes_tst_num_relevantfeatures = (
            None,
            None,
            None,
        )

    if args.dataset == "adult_short" or args.dataset == "credit" or args.dataset == "intrusion":
        Xtst = X_test
        X = X_train
        ytst = y_test
        y = y_train

    if split == "val":  # hold out the end of the training part; the test set stays unused
        n_fit = int(training_data_por * len(X))
        X, Xtst = X[:n_fit], X[n_fit:]
        y, ytst = y[:n_fit], y[n_fit:]
        if datatypes_tr is not None:
            datatypes_tr, datatypes_tst = datatypes_tr[:n_fit], datatypes_tr[n_fit:]
            datatypes_tst_num_relevantfeatures = np.sum(datatypes_tst, axis=1)

    return (
        X,
        Xtst,
        y,
        ytst,
        x_tot,
        y_tot,
        datatypes_tr,
        datatypes_tst,
        datatypes_tst_num_relevantfeatures,
    )


def get_net(
    x_tot: np.ndarray, args: argparse.Namespace
) -> tuple[FC | FC_net, nn.CrossEntropyLoss, optim.SGD]:
    output_num = 4 if args.dataset == "intrusion" else 2
    _sample_num, input_num = x_tot.shape
    if args.method == "nn":
        if args.which_net == "FC_net":
            hidden_dim = 400
            which_norm = "weight_norm"
            model: FC | FC_net = FC_net(input_num, output_num, hidden_dim, which_norm)
        else:
            model = FC(input_num, output_num)
        criterion = nn.CrossEntropyLoss()
        # optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)
        optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)

    return model, criterion, optimizer


def train(
    args: argparse.Namespace,
    model: nn.Module,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    X: np.ndarray,
    Xtst: np.ndarray,
    y: np.ndarray,
    ytst: np.ndarray,
) -> str:
    num_repeat = 1
    iter_sigmas = np.array([0.0])
    if args.method == "nn":
        LR_model0: dict[int, dict[str, Any]] = {}
    for _k in range(iter_sigmas.shape[0]):
        for repeat_idx in range(num_repeat):
            for epoch in range(args.train_epochs):
                logger.info("epoch number: %s", epoch)
                optimizer.zero_grad()
                ypred_tr = model(torch.Tensor(X))
                loss = criterion(ypred_tr, torch.LongTensor(y))
                loss.backward()
                optimizer.step()

                ###########
                # TEST per epoch
                y_pred = model(torch.Tensor(Xtst))
                y_pred = torch.argmax(y_pred, dim=1)
                accuracy = np.sum(np.round(y_pred.detach().cpu().numpy().flatten()) == ytst) / len(
                    ytst,
                )
                logger.info("test accuracy: %s", accuracy)

            LR_model0[repeat_idx] = model.state_dict()

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    saved_model_path = str(
        CHECKPOINTS_DIR
        / f"{args.dataset}_{args.method}_LR_model0_epochs_{args.train_epochs:d}_acc_{accuracy:.2f}",
    )
    np.save(saved_model_path, LR_model0)  # type: ignore[arg-type]  # np.save pickles the arbitrary dict as an object array
    logger.info("Model saved")
    return saved_model_path


def test(
    args: argparse.Namespace,
    model: nn.Module,
    Xtst: np.ndarray,
    ytst: np.ndarray,
    datatypes_tst: np.ndarray | None,
) -> None:
    dataset = args.dataset
    Xtst_means = np.mean(Xtst, 0)
    logger.info("dataset: %s", args.dataset)
    # pruning
    if args.prune:
        logger.info("testing a subset of features")
        features_num = np.arange(Xtst.shape[1])

        # experimental feature
        def powerset(iterable: Iterable[int]) -> chain[tuple[int, ...]]:
            "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
            s = list(iterable)
            return chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))

        test = Xtst.copy()

        ktop = args.ktop
        met = args.met  # 1-bif,  2-shap, 3-invase 4-l2x
        met_names = {1: "bif", 2: "shap", 3: "invase", 4: "l2x", 5: "shap"}

        if 1:
            if args.testtype == "global":  # global test
                global_json_path = DATA_DIR / "rankings" / "global_ranks"
                logger.info("The ranks from the JSON file in %s", global_json_path)
                with open(global_json_path) as f:
                    data = json.load(f)
                try:
                    rank_str = data[args.dataset][met]
                except KeyError:
                    sys.exit("\nError: The dataset is not suited for global selection")
                rank = [int(num) for num in rank_str.strip().split(",")]
                # important_features = result
                important_features = rank[:ktop]
                unimportant_features = np.delete(features_num, important_features)
                logger.debug("important features: %s for met %s", important_features, met)
                # pruning global
                logger.info("pruning global")
                test[:, unimportant_features] = Xtst_means[unimportant_features]
                # test[:, unimportant_features] = 0

            else:  # local test
                k = args.ktop
                met = args.met  # 1-bif,  2-shap, 3-invase 4-l2x
                met_names = {0: "bif", 1: "shap", 2: "invase", 3: "l2x", 4: "lime"}
                logger.info("Method: %s", met_names[met])

                if args.dataset == "adult_short" and met != 1 and met != 4:
                    dataset = "adult"

                if met == 0:
                    dir_ranks = OUTPUTS_DIR / "rankings"
                elif met == 1:
                    dir_ranks = EXPERIMENTS_DIR / "comparison_methods" / "SHAP" / "ranks"
                elif met == 2:
                    dir_ranks = (
                        EXPERIMENTS_DIR
                        / "comparison_methods"
                        / "INVASE"
                        / "INVASE_custom_datasets"
                        / "ranks"
                    )
                elif met == 3:
                    dir_ranks = EXPERIMENTS_DIR / "comparison_methods" / "L2X" / "ranks"
                elif met == 4:
                    dir_ranks = EXPERIMENTS_DIR / "comparison_methods" / "LIME" / "ranks"

                if met == 2 or met == 3:
                    file = f"instance_featureranks_test_{met_names[met]}_{dataset}_k_{k}.npy"
                if met == 4:
                    file = f"{dataset}_local_ranks.npy"
                if met == 1:
                    file = "shap_" + dataset + ".npy"

                features_rank = np.load(dir_ranks / file)
                # features_rank = np.flip(features_rank) if met ==4 else features_rank
                unimportant_features_instance = features_rank[
                    :,
                    k:,
                ]  # works for constant k real world datasets
                if "syn" in dataset:
                    important_features_instance_onehot = np.zeros_like(features_rank)
                    for i in range(len(features_rank)):
                        imp_feat = features_rank[i, : k + 1]
                        important_features_instance_onehot[i, imp_feat] = 1

                # pruning local
                logger.debug("unimportant features shape: %s", unimportant_features_instance.shape)
                logger.info("pruning local")
                for i, _data in enumerate(test):
                    test[i, unimportant_features_instance[i]] = Xtst_means[
                        unimportant_features_instance[i]
                    ]

            ###########################
            # pruning (both local and global)
            # zeroing values in the input dataset
            logger.debug("the shape of test dataset is: %s", test.shape)

            i = 0  # choose a sample
            # loading the trained model on a dataset (credit, adult, intrusion, etc.)
            found = resolve_g_checkpoint(dataset)
            if found is None:
                sys.exit(f"No model g checkpoint for {dataset} in {CHECKPOINTS_DIR}")
            checkpoint_model = np.load(found, allow_pickle=True)
            logger.info("Loaded original checkpoint: %s", found.name)
            model.load_state_dict(checkpoint_model[()][0], strict=False)
            # testing the subset of features on a trained model
            y_pred = model(torch.Tensor(test))
            y_pred = torch.argmax(y_pred, dim=1)
            accuracy = np.sum(np.round(y_pred.detach().cpu().numpy().flatten()) == ytst) / len(ytst)
            logger.info("test accuracy: %s", accuracy)

            #######################
            # for synthetic we compute mcc

            if "syn" in dataset:
                mcc = matthews_corrcoef(
                    important_features_instance_onehot.flatten(),
                    datatypes_tst.flatten(),  # type: ignore[union-attr]  # datatypes_tst is never None for "syn" datasets
                )
                logger.info("MCC: %s", mcc)


def main() -> None:
    args = get_args()
    set_seed(args.seed)
    (
        X,
        Xtst,
        y,
        ytst,
        x_tot,
        _y_tot,
        _datatypes_tr,
        datatypes_tst,
        _datatypes_tst_num_relevantfeatures,
    ) = get_data(args, list(SYNTHETIC_GENERATORS))
    model, criterion, optimizer = get_net(x_tot, args)

    #################
    # TRAIN

    if args.mode == "train":
        train(args, model, optimizer, criterion, X, Xtst, y, ytst)
    ###########################################
    # TEST FOR SYNTHETIC DATASETS (GLOBAL AND LOCAL) (TABLE 1)
    elif args.mode == "test":
        test(args, model, Xtst, ytst, datatypes_tst)


if __name__ == "__main__":
    main()
