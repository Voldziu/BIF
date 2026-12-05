import pickle

import numpy as np

from bif.data.tab_dataloader import load_adult_short, load_credit, load_intrusion
from bif.paths import DATA_DIR

# dataset name -> (path relative to DATA_DIR, whether the file stores datatypes)
SYNTHETIC_DATASETS = {
    "xor": ("synthetic/XOR/dataset_XOR.npy", False),
    "subtract": ("synthetic/subtract/dataset_subtract.npy", False),
    "xor_mean5": ("synthetic/XOR/dataset_XOR_mean5.npy", False),
    "orange_skin": ("synthetic/orange_skin/dataset_orange_skin.npy", False),
    "orange_skin_mean5": (
        "synthetic/orange_skin/dataset_orange_skin_mean5.npy",
        False,
    ),
    "nonlinear_additive": (
        "synthetic/nonlinear_additive/dataset_nonlinear_additive.npy",
        False,
    ),
    "alternating": ("synthetic/alternating/dataset_alternating.npy", True),
    "syn4": ("synthetic/invase/dataset_syn4.npy", True),
    "syn4_mean5": ("synthetic/invase/dataset_syn4_mean5.npy", True),
    "syn5": ("synthetic/invase/dataset_syn5.npy", True),
    "syn6": ("synthetic/invase/dataset_syn6.npy", True),
    "total": ("synthetic/qtip/dataset_total.npy", True),
}


def synthetic_data_loader(dataset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    datatypes = None

    if dataset == "credit":
        X_train, y_train, X_test, y_test = load_credit()
        x_tot = np.concatenate([X_train, X_test])
        y_tot = np.concatenate([y_train, y_test])

    elif dataset == "adult":
        # X_train, y_train, X_test, y_test = load_credit()
        # x_tot = np.concatenate([X_train, X_test])
        # y_tot = np.concatenate([y_train, y_test])

        with open(DATA_DIR / "adult" / "adult.p", "rb") as f:
            u = pickle._Unpickler(f)
            u.encoding = "latin1"  # type: ignore[attr-defined]  # typeshed omits _Unpickler.encoding
            data = u.load()
            y_tot, x_tot = data

    elif dataset == "adult_short":
        X_train, y_train, X_test, y_test = load_adult_short()
        x_tot = np.concatenate([X_train, X_test])
        y_tot = np.concatenate([y_train, y_test])

    elif dataset == "intrusion":
        X_train, y_train, X_test, y_test = load_intrusion()
        x_tot = np.concatenate([X_train, X_test])
        y_tot = np.concatenate([y_train, y_test])

    else:
        relative_path, has_datatypes = SYNTHETIC_DATASETS[dataset]
        loaded = np.load(DATA_DIR / relative_path, allow_pickle=True)[()]
        x_tot = loaded["x"]
        y_tot = loaded["y"]
        if has_datatypes:
            datatypes = loaded["datatypes"]

    return x_tot, y_tot, datatypes

    return x_tot, y_tot, datatypes
