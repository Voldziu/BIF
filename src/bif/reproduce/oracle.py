"""Exact upper bound of the global accuracy on k features (Table 2, informative).

The protocol is the one of `featimp.test_pruned` for global switches: features outside the
kept set are replaced by their mean over `X_test`, and a fresh model g is applied in train
mode (BatchNorm normalises with the statistics of the modified test set). The bound is the
best accuracy over every set of k features, so no ranking can do better under this protocol.
"""

import itertools
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bif.checkpoints import G_CHECKPOINTS, g_checkpoint_path
from bif.models.nn_3hidden import FC
from bif.utils.logger import get_logger

logger = get_logger(__name__)

ORACLE_DATASETS = ["adult_short", "credit"]
ORACLE_KS = [1, 3, 5]
PROTOCOL = (
    "featimp.test_pruned (global): features outside the set replaced by their X_test mean, "
    "model g in train mode (BatchNorm on the modified test set), accuracy = mean(argmax == y)"
)


def load_model_g(dataset: str, num_feat: int) -> FC:
    """Model g of `dataset` exactly as test_pruned builds it (train mode, 2 outputs)."""
    model = FC(num_feat, 2)
    state = np.load(g_checkpoint_path(dataset), allow_pickle=True)
    model.load_state_dict(state[()][0], strict=False)
    return model


def evaluate_subset(
    model: FC,
    X_test: torch.Tensor,
    means: torch.Tensor,
    y_test: np.ndarray,
    keep: tuple[int, ...],
) -> float:
    """Accuracy of model g when only the features in `keep` are kept (bit-equal to test_pruned)."""
    mask = torch.zeros(X_test.shape[1], dtype=torch.bool)
    mask[list(keep)] = True
    with torch.no_grad():
        y_pred = torch.argmax(model(torch.where(mask, X_test, means)), dim=1)
    accuracy: float = np.sum(np.round(y_pred.detach().cpu().numpy().flatten()) == y_test) / len(
        y_test
    )
    return accuracy


def load_test_data(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    """X_test and y_test as `bif` loads them (real datasets do not depend on the seed)."""
    from bif.run import build_args, synthetic
    from bif.train_network import get_data

    _X, X_test, _y, y_test, *_ = get_data(build_args({"dataset": dataset, "seed": 0}), synthetic)
    return X_test, y_test


def oracle_bound(
    dataset: str, k: int, data: tuple[np.ndarray, np.ndarray] | None = None
) -> dict[str, Any]:
    """Best accuracy over all sets of k features; the first set in combinations order wins ties."""
    X_test, y_test = data if data is not None else load_test_data(dataset)
    num_feat = X_test.shape[1]
    model = load_model_g(dataset, num_feat)
    X_t = torch.Tensor(X_test)
    means = torch.Tensor(np.mean(X_test, 0))
    best: tuple[float, tuple[int, ...]] | None = None
    n = 0
    for keep in itertools.combinations(range(num_feat), k):
        acc = evaluate_subset(model, X_t, means, y_test, keep)
        n += 1
        if best is None or acc > best[0]:
            best = (acc, keep)
    assert best is not None
    return {
        "dataset": dataset,
        "k": k,
        "bound": float(best[0]),
        "best_features": list(best[1]),
        "g_checkpoint": G_CHECKPOINTS[dataset],
        "n_test": len(y_test),
        "n_subsets": n,
    }


def compute_oracle(
    datasets: list[str], ks: list[int], threads: int, commit: str = "unknown"
) -> dict[str, Any]:
    """Bounds for every (dataset, k); a dataset whose data cannot be loaded is skipped."""
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    entries: list[dict[str, Any]] = []
    try:
        for ds in datasets:
            try:
                data = load_test_data(ds)
            except (OSError, SystemExit) as e:  # e.g. credit is not in the repository
                logger.warning("oracle: skipping %s, data not available (%r)", ds, e)
                continue
            for k in ks:
                entry = oracle_bound(ds, k, data)
                entry.update(
                    threads=threads,
                    git_commit=commit,
                    timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
                )
                logger.info(
                    "oracle %s k=%d: %.4f with features %s (%d sets)",
                    ds,
                    k,
                    entry["bound"],
                    entry["best_features"],
                    entry["n_subsets"],
                )
                entries.append(entry)
    finally:
        torch.set_num_threads(torch_threads)
    return {"protocol": PROTOCOL, "entries": entries}


def oracle_file(results: Path) -> Path:
    return results.parent / "oracle.json"


def write_oracle(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def read_oracle(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text())
    return data
