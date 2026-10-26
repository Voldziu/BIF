import argparse
import copy
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from bif.featimp import seed_suffix, test_get_switches, test_pruned, test_pruned_syn, train_switches
from bif.paths import CHECKPOINTS_DIR, OUTPUTS_DIR
from bif.train_network import get_data, get_net
from bif.train_network import train as train_network
from bif.utils.logger import get_logger
from bif.utils.seed import set_seed

logger = get_logger(__name__)

########################3
# ARGS


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    # general
    parser.add_argument(
        "--dataset", default="xor"
    )  # xor, orange_skin, nonlinear_additive, alternating, syn4, syn5, syn6, adult_short, credit, intrusion
    parser.add_argument("--load_dataset", default=1, type=int)
    parser.add_argument("--method", default="nn")
    parser.add_argument("--batch", default=200, type=int)
    parser.add_argument("--epochs", default=5, type=int)  # 7
    parser.add_argument("--lr", default=0.01, type=float)
    # for switch training
    parser.add_argument("--num_Dir_samples", default=200, type=int)
    parser.add_argument("--alpha", default=0.01, type=float)
    parser.add_argument("--kl_term", default=1, type=int)

    parser.add_argument("--point_estimate", default=1, type=int)
    parser.add_argument("--switch_nn", default=0, type=int)

    parser.add_argument("--train_model", default=0, type=int)
    parser.add_argument("--train_switches", default=1, type=int)
    parser.add_argument("--test_switches", default=1, type=int)
    # for instance wise training switch_nn=1, and 0 for global

    parser.add_argument("--training_local", default=0, type=int)
    parser.add_argument("--local_training_iter", default=200, type=int)
    parser.add_argument("--set_hooks", default=1, type=int)
    parser.add_argument("--load_params", default=1, type=int)

    parser.add_argument("--ktop_real", default=3, type=int)
    parser.add_argument("--runs_num", default=1, type=int)

    # training a mdel
    parser.add_argument("--mode", default="train")  # test, train
    parser.add_argument("--testtype", default="local")  # global, local
    parser.add_argument("--prune", default=1, type=int)  # tests the subset of features
    parser.add_argument("--ktop", default=5, type=int)
    parser.add_argument("--met", default=4, type=int)  # 0-bif,  1-shap, 2-invase 3-l2x 4-lime
    parser.add_argument("--train_epochs", default=500, type=int)  # 500
    parser.add_argument("--which_net", default="FC")
    parser.add_argument("--seed", default=None, type=int)
    # parse
    args = parser.parse_args()

    if args.load_params:
        with open(Path(__file__).parent / "utils" / "params.yml") as f:
            opt = yaml.safe_load(f)
        for key, params in opt.items():
            if key == args.dataset:
                for key, value in params.items():
                    setattr(args, key, value)
        logger.debug("arguments: %s", args)

    return args


synthetic = [
    "xor",
    "subtract",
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

checkpoints = {
    "subtract": str(CHECKPOINTS_DIR / "subtract_nn_LR_model0_epochs_500_acc_0.99.npy"),
    "xor": str(CHECKPOINTS_DIR / "xor_nn_LR_model0_epochs_500_acc_0.97.npy"),
    "orange_skin": str(CHECKPOINTS_DIR / "orange_skin_nn_LR_model0_epochs_500_acc_1.00.npy"),
    "nonlinear_additive": str(
        CHECKPOINTS_DIR / "nonlinear_additive_nn_LR_model0_epochs_500_acc_0.98.npy"
    ),
    "syn4": str(CHECKPOINTS_DIR / "syn4_nn_LR_model0_epochs_500_acc_0.65.npy"),
    "syn5": str(CHECKPOINTS_DIR / "syn5_nn_LR_model0_epochs_500_acc_0.68.npy"),
    "syn6": str(CHECKPOINTS_DIR / "syn6_nn_LR_model0_epochs_500_acc_0.74.npy"),
    "adult_short": str(CHECKPOINTS_DIR / "adult_short_nn_LR_model0_epochs_2000_acc_0.84.npy"),
    "credit": str(CHECKPOINTS_DIR / "credit_nn_LR_model0_epochs_2000_acc_0.97.npy"),
    "intrusion": str(CHECKPOINTS_DIR / "intrusion_nn_LR_model0_epochs_250_acc_0.96.npy"),
}


def write_to_csv(args: argparse.Namespace, accuracy: float, date: str) -> None:
    results_dir = OUTPUTS_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    filename = results_dir / f"grad_results_{args.dataset}.csv"
    with open(filename, "a+") as file:
        file.write(
            f"{args.point_estimate}, {args.switch_nn}, {args.kl_term}, {args.alpha}, {args.batch}, {args.epochs}, {args.lr}, {args.num_Dir_samples},-,-,{accuracy},-,{date},{args.seed if args.seed is not None else '-'}\n"
        )


def run_once(args: argparse.Namespace) -> float | None:
    set_seed(args.seed)
    torch.set_printoptions(precision=4, sci_mode=False)  # type: ignore[no-untyped-call]  # torch's set_printoptions is untyped
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "checkpoints_bif").mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "rankings" / "global").mkdir(parents=True, exist_ok=True)

    #######################################
    # DATA
    (
        X,
        Xtst,
        y,
        ytst,
        x_tot,
        _y_tot,
        datatypes_tr,
        datatypes_tst,
        _datatypes_tst_num_relevantfeatures,
    ) = get_data(args, synthetic)

    #####################################
    # TRAINING MODEL with data from scratch. this model is used to infer the feature importance weights

    model, criterion, optimizer = get_net(x_tot, args)

    if not args.train_model and args.dataset not in checkpoints:
        sys.exit(
            f"No checkpoint for {args.dataset}. Please add path to checkpoints or select args.train_model"
        )

    if args.train_model and args.mode == "train":
        saved_model_path = (
            train_network(args, model, optimizer, criterion, X, Xtst, y, ytst) + ".npy"
        )
    else:
        saved_model_path = checkpoints[args.dataset]
    ##############
    # TEST FOR SYNTHETIC DATASETS (GLOBAL AND LOCAL) (TABLE 1)

    if "syn" in args.dataset and not args.switch_nn:
        sys.exit("Please use local setting to test alternating datasets")

    #####################################
    # TRAIN SWITCHES (BOTH LOCAL AND GLOBAL)

    # load pretrained model g for the switch model
    loaded_model = np.load(saved_model_path, allow_pickle=True)
    logger.info("Loaded: %s", saved_model_path)

    switch_path = None
    if args.train_switches:
        switch_path = train_switches(
            args, loaded_model, X, Xtst, y, ytst, datatypes_tr, datatypes_tst
        )

    ####################################3
    # TEST SWITCHES (BOTH LOCAL AND GLOBAL)

    if not args.test_switches:
        return None

    logger.info("Testing:")

    output_num = 4 if args.dataset == "intrusion" else 2

    # get switches
    if args.switch_nn:  # getting lcaol switches from the importance net
        S, datatypes_test_samp_arg, _datatypes_test_samp_onehot, inputs_test_samp = (
            test_get_switches(
                args.dataset,
                args.switch_nn,
                False,
                output_num,
                Xtst,
                ytst,
                datatypes_tst,
                args,
                switch_path,
            )
        )
        logger.info("Got local switches from the importance network")
        if not args.point_estimate:
            S = torch.mean(S, axis=2)  # type: ignore[call-overload]  # torch accepts the numpy-style axis alias, its stubs do not
    else:  # get global switches
        global_switch_path: Path | str
        if switch_path is None:
            global_switch_path = (
                OUTPUTS_DIR
                / "rankings"
                / "global"
                / f"global_{args.dataset}_pointest_{args.point_estimate}_batch_{args.batch}_lr_{args.lr}_epochs_{args.epochs}_alpha_{args.alpha}{seed_suffix(args)}.pt"
            )
        else:
            global_switch_path = switch_path
        ts = os.path.getmtime(global_switch_path)
        logger.info(
            "switches from: %s, %s",
            global_switch_path,
            datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M:%S"),
        )
        S = torch.load(global_switch_path)
        logger.debug("Switch global loaded: %s", S)
        inputs_test_samp = torch.Tensor(Xtst)
        datatypes_test_samp_arg = None

    if args.dataset in synthetic:
        # mcc how many important features have been detected (true positive features)
        accuracy = test_pruned_syn(
            S, args, Xtst, ytst, datatypes_tst, datatypes_test_samp_arg, synthetic
        )
    else:
        # classification accuracy with a subset of features
        accuracy = test_pruned(
            S, inputs_test_samp, args.ktop_real, saved_model_path, Xtst, ytst, args
        )

    logger.info("Tested on the subset of features chosen for each instance")

    datetime_uni = datetime.now()
    date = datetime_uni.strftime("%d/%m/%y")
    date_time = datetime_uni.strftime("%Y-%m-%d %H:%M:%S")
    logger.info("%s", date_time)

    write_to_csv(args, accuracy, date)
    return accuracy


def main() -> None:
    args = get_args()
    runs = args.runs_num
    first_seed = args.seed if args.seed is not None else (0 if runs > 1 else None)
    results: list[float] = []
    for i in range(runs):
        run_args = copy.copy(args)
        run_args.seed = None if first_seed is None else first_seed + i
        accuracy = run_once(run_args)
        if accuracy is not None:
            results.append(accuracy)
    if runs > 1 and len(results) > 1:
        metric = "mcc" if args.dataset in synthetic else "accuracy"
        assert first_seed is not None
        logger.info(
            "%s over %d runs (seeds %d..%d): %.4f ± %.4f %s",
            metric,
            len(results),
            first_seed,
            first_seed + runs - 1,
            np.mean(results),
            np.std(results, ddof=1),
            results,
        )


if __name__ == "__main__":
    main()
