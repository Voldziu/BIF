"""Does post-hoc accuracy reward putting the class into the POSITION of the chosen patches?

Three tests per (importance network, seed, k), on the networks and learning rates of the
architecture experiment (stage 2: full training part, test set):

  mask_only   a logistic regression sees only WHICH 49 patches were chosen (no pixels), trained
              on the training part's masks, scored on the test set. High = the choice alone
              tells the class.
  swap_same   each test image keeps its pixels but gets the patch choice of another test image
              of the SAME class.
  swap_opp    the same with a donor of the OPPOSITE class. If the post-hoc classifier follows the
              positions, accuracy falls below 0.5: it predicts the donor's class.
  random      k patches drawn at random, as the floor.

Run: uv run python docs/importance-network/leak-check/check_leak.py
Writes outputs/importance-network/leak_check.json (one record per network, seed, k).
"""

import copy
import json
from typing import Any

import numpy as np
import torch as pt
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

from bif.importance_network.core import CANDIDATE_SEED_OFFSET, KS, train_shared_g
from bif.mnist import switch_mnist_featimp as featimp
from bif.mnist.importance_networks import build_network
from bif.mnist.mnist_posthoc_accuracy_eval import BinarizedTestClassifier
from bif.mnist.mnist_utils import switch_select_data, top_k_patch_mask
from bif.mnist.switch_model_wrapper import SwitchNetWrapper
from bif.paths import OUTPUTS_DIR
from bif.utils.logger import get_logger
from bif.utils.seed import set_seed

logger = get_logger(__name__)

NETWORKS = ("mlp-paper", "mlp-30", "cnn-wide", "cnn-local", "global")
SEEDS = (0, 1, 2, 3, 4)
RESULTS = OUTPUTS_DIR / "importance-network" / "results.jsonl"
OUT = OUTPUTS_DIR / "importance-network" / "leak_check.json"
DEVICE = pt.device("cpu")
THREADS = 2


def chosen_lrs() -> dict[str, float]:
    """Learning rate each network ran with on the test set (stage 2 of the experiment)."""
    lrs: dict[str, float] = {}
    for line in RESULTS.read_text().splitlines():
        r = json.loads(line)
        if r["stage"] == "test":
            lrs[r["candidate"]] = r["lr"]
    return lrs


def pixel_mask(patches: np.ndarray) -> np.ndarray:
    """n x 784 boolean pixel mask of an n x 49 patch mask (patches row-major, 4x4 each)."""
    grid = patches.reshape(-1, 7, 7)
    return np.repeat(np.repeat(grid, 4, axis=1), 4, axis=2).reshape(-1, 784)


def posthoc_accuracy(classifier: pt.nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    with pt.no_grad():
        logits = classifier(pt.tensor(x, dtype=pt.float32))
    return float(((logits > 0).numpy() == (y > 0.5)).mean())


def donors(y: np.ndarray, same_class: bool, rng: np.random.Generator) -> np.ndarray:
    """For every image the index of another image of the same (or the opposite) class."""
    out = np.empty(len(y), dtype=int)
    for c in (0.0, 1.0):
        pool = np.flatnonzero((y == c) if same_class else (y != c))
        idx = np.flatnonzero(y == c)
        pick = rng.choice(pool, size=len(idx))
        clash = pick == idx  # never the image itself
        pick[clash] = pool[(np.searchsorted(pool, pick[clash]) + 1) % len(pool)]
        out[idx] = pick
    return out


def run(name: str, lr: float, seed: int, shared: Any) -> list[dict[str, Any]]:
    classifier = copy.deepcopy(shared.classifier)
    set_seed(seed + CANDIDATE_SEED_OFFSET)
    selector = build_network(name).to(DEVICE)
    model = SwitchNetWrapper(selector, classifier).to(DEVICE)
    featimp.train_selector(model, shared.train_loader, shared.switch_epochs, lr, DEVICE)

    # test first, exactly as the experiment does; then the training part in batches of the same size
    x_te, y_te, sel_te, _ = switch_select_data(selector, shared.eval_loader, DEVICE)
    train_eval = DataLoader(shared.train_loader.dataset, batch_size=1000, shuffle=True)
    _x_tr, y_tr, sel_tr, _ = switch_select_data(selector, train_eval, DEVICE)

    posthoc = BinarizedTestClassifier(label_a=3, label_b=8).to(DEVICE).eval()
    rng = np.random.default_rng(seed)
    same, opp = donors(y_te, True, rng), donors(y_te, False, rng)
    records = []
    for k in KS:
        m_te, m_tr = top_k_patch_mask(sel_te, k), top_k_patch_mask(sel_tr, k)
        probe = LogisticRegression(max_iter=2000).fit(m_tr, y_tr)
        random_mask = np.zeros_like(m_te)
        for row in random_mask:
            row[rng.choice(49, size=k, replace=False)] = True
        records.append(
            {
                "network": name,
                "lr": lr,
                "seed": seed,
                "k": k,
                "own": posthoc_accuracy(posthoc, x_te * pixel_mask(m_te), y_te),
                "mask_only": float(probe.score(m_te, y_te)),
                "swap_same": posthoc_accuracy(posthoc, x_te * pixel_mask(m_te[same]), y_te),
                "swap_opp": posthoc_accuracy(posthoc, x_te * pixel_mask(m_te[opp]), y_te),
                "random": posthoc_accuracy(posthoc, x_te * pixel_mask(random_mask), y_te),
            }
        )
    return records


def main() -> None:
    pt.set_num_threads(THREADS)
    lrs = chosen_lrs()
    records: list[dict[str, Any]] = []
    for seed in SEEDS:
        shared = train_shared_g(seed, validation=False)
        for name in NETWORKS:
            records += run(name, lrs[name], seed, shared)
            logger.info("%s seed %d done", name, seed)
    OUT.write_text(json.dumps(records, indent=1))

    keys = ("own", "mask_only", "swap_same", "swap_opp", "random")
    for k in KS:
        logger.info("k = %d: mean over %d seeds  %s", k, len(SEEDS), "  ".join(keys))
        for name in NETWORKS:
            rows = [r for r in records if r["network"] == name and r["k"] == k]
            means = "  ".join(f"{np.mean([r[key] for r in rows]):.3f}" for key in keys)
            logger.info("  %-10s %s", name, means)


if __name__ == "__main__":
    main()
