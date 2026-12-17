"""Robust evaluation of the architecture experiment's candidates (decisions 2-6 and 8).

Every candidate is retrained exactly as in stage 2 (`core.train_candidate`: the same g, seed
and learning rate), and its patch choice is scored with content sufficiency, faithfulness to g,
the diagnostics and, for comparison, the post-hoc accuracy again. The baselines and the label
coder are runs of their own under reserved names, once per seed.

Records go to outputs/importance-network/robust.jsonl through `bif.reproduce.store`, one per
(name, seed, k); resume works as in the architecture experiment. Its results file and report
are only read.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn

from bif.importance_network.analysis import chosen_lrs
from bif.importance_network.core import (
    KS,
    Loader,
    SharedG,
    TrainedCandidate,
    candidate_posthoc,
    train_candidate,
    train_shared_g,
)
from bif.importance_network.measures import (
    EVALUATOR_DIR,
    EVALUATOR_EPOCHS,
    EVALUATOR_SEEDS,
    content_sufficiency,
    donors,
    faithfulness,
    ink_patch_mask,
    label_coder_mask,
    load_or_train_evaluator,
    mask_probe,
    posthoc_accuracy,
    uniform_patch_mask,
)
from bif.importance_network.runner import RESULTS_FILE, Training, quiet_console
from bif.mnist.importance_networks import cost
from bif.mnist.mnist_posthoc_accuracy_eval import BinarizedTestClassifier
from bif.mnist.mnist_utils import switch_select_data, top_k_patch_mask
from bif.paths import OUTPUTS_DIR
from bif.reproduce.runner import git_commit
from bif.reproduce.store import append_records, done_keys, hp_hash, read_records
from bif.utils.env import env_fingerprint
from bif.utils.logger import get_logger

logger = get_logger(__name__)

ROBUST_FILE = OUTPUTS_DIR / "importance-network" / "robust.jsonl"
CELL_PREFIX = "importance-network-robust"
STAGE = "robust"

# reserved names: rows that are not candidates (decision 6)
RANDOM = "random"  # k patches uniform: both measures
RANDOM_INK = "random-ink"  # k patches with ink: faithfulness only
LABEL_CODER = "label-coder"  # a choice from the class alone: the diagnostic of decision 5
RESERVED = (RANDOM, RANDOM_INK, LABEL_CODER)

# streams of the generators of decision 4, created after the candidate has made its choice
_STREAMS = {RANDOM: 1, RANDOM_INK: 2, LABEL_CODER: 3, "donors": 4}
_DEVICE = torch.device("cpu")
_SELECT_BATCH = 1000

# the measures of one record; None where the row does not have the measure
FIELDS = (
    "posthoc",  # accuracy of the stored post-hoc classifier (the old measure)
    "sufficiency",  # content sufficiency, evaluator of seed 0
    "sufficiency_alt",  # the same with the evaluator of seed 1 (stability only)
    "flip",  # share of images whose class under g changes after the removal
    "conf_drop",  # mean drop of g's probability of its own class after the removal
    "swap_sufficiency",  # content sufficiency with the patches of an opposite-class image
    "probe",  # accuracy of the class from the mask alone (logistic regression)
)

Record = dict[str, Any]
Measures = dict[str, float | None]  # one value per field of `FIELDS`


@dataclass(frozen=True)
class RobustSpec:
    name: str  # a candidate or a reserved name
    seed: int
    lr: float | None  # the learning rate of stage 2; None for a reserved name


@dataclass(frozen=True)
class Models:
    """The fixed models every run of a process scores with."""

    evaluator: nn.Module  # seed 0: the results
    evaluator_alt: nn.Module  # seed 1: stability check
    posthoc: nn.Module  # the stored post-hoc classifier of Tab. 4


def cell_id(name: str) -> str:
    return f"{CELL_PREFIX}/{name}"


def spec_hp_hash(spec: RobustSpec) -> str:
    return hp_hash({"lr": spec.lr})


def _arrays(dataset: Any) -> tuple[np.ndarray, np.ndarray]:
    """Images and labels of a `BinarizedMnistDataset`, read without a loader (no RNG use)."""
    return np.asarray(dataset.smp, dtype=np.float32), np.asarray(dataset.tgt)


def _empty() -> Measures:
    return dict.fromkeys(FIELDS)


def _rng(seed: int, stream: str) -> np.random.Generator:
    """A generator of its own for (seed, stream): the global ones are never touched."""
    return np.random.default_rng([seed, _STREAMS[stream]])


def _selection(selector: nn.Module, x: np.ndarray) -> np.ndarray:
    """Patch scores of `x`, as `switch_select_data` gives them, in order and without a loader."""
    batches = [
        (torch.from_numpy(x[i : i + _SELECT_BATCH]), torch.zeros(0))
        for i in range(0, len(x), _SELECT_BATCH)
    ]
    return switch_select_data(selector, cast(Loader, batches), _DEVICE)[2]


def score_candidate(
    shared: SharedG, trained: TrainedCandidate, models: Models
) -> tuple[dict[int, Measures], dict[int, float]]:
    """All measures per k of a trained candidate, and its post-hoc accuracies on their own.

    The post-hoc accuracy is computed exactly as in `run_candidate`. Everything after it uses
    generators of its own, so it cannot change that value.
    """
    posthoc = candidate_posthoc(shared, trained)
    x, y = trained.x, trained.y
    opposite = donors(y, False, _rng(shared.seed, "donors"))
    x_train, y_train = _arrays(shared.train_loader.dataset)
    train_selection = _selection(trained.selector, x_train)
    out: dict[int, Measures] = {}
    for k in KS:
        keep = top_k_patch_mask(trained.selection, k)
        flip, drop = faithfulness(shared.classifier, x, keep)
        out[k] = {
            "posthoc": posthoc[k],
            "sufficiency": content_sufficiency(models.evaluator, x, y, keep),
            "sufficiency_alt": content_sufficiency(models.evaluator_alt, x, y, keep),
            "flip": flip,
            "conf_drop": drop,
            "swap_sufficiency": content_sufficiency(models.evaluator, x, y, keep[opposite]),
            "probe": mask_probe(top_k_patch_mask(train_selection, k), y_train, keep, y),
        }
    return out, posthoc


def score_reserved(shared: SharedG, name: str, models: Models) -> dict[int, Measures]:
    """A baseline or the label coder on the test set of `shared` (decisions 4 and 5).

    Depends on the seed alone and leaves the global numpy and torch generators untouched.
    """
    x, y = _arrays(shared.eval_loader.dataset)
    rng = _rng(shared.seed, name)
    out: dict[int, Measures] = {}
    for k in KS:
        m = _empty()
        if name == RANDOM:
            keep = uniform_patch_mask(len(x), k, rng)
            m["posthoc"] = posthoc_accuracy(models.posthoc, x, y, keep)
            m["sufficiency"] = content_sufficiency(models.evaluator, x, y, keep)
            m["sufficiency_alt"] = content_sufficiency(models.evaluator_alt, x, y, keep)
            m["flip"], m["conf_drop"] = faithfulness(shared.classifier, x, keep)
        elif name == RANDOM_INK:
            m["flip"], m["conf_drop"] = faithfulness(
                shared.classifier, x, ink_patch_mask(x, k, rng)
            )
        elif name == LABEL_CODER:
            keep = label_coder_mask(y, k, rng)
            _, y_train = _arrays(shared.train_loader.dataset)
            m["posthoc"] = posthoc_accuracy(models.posthoc, x, y, keep)
            m["sufficiency"] = content_sufficiency(models.evaluator, x, y, keep)
            m["sufficiency_alt"] = content_sufficiency(models.evaluator_alt, x, y, keep)
            m["probe"] = mask_probe(label_coder_mask(y_train, k, rng), y_train, keep, y)
        else:
            raise ValueError(f"not a reserved name: {name!r}")
        out[k] = m
    return out


def records_of(
    spec: RobustSpec,
    measures: dict[int, Measures],
    threads: int,
    commit: str,
    training: Training,
    evaluator_epochs: int,
    train_seconds: float | None = None,
) -> list[Record]:
    c = None if spec.name in RESERVED else cost(spec.name)
    return [
        {
            "candidate": spec.name,
            "lr": spec.lr,
            "stage": STAGE,
            "seed": spec.seed,
            "k": k,
            **measures[k],
            "params": None if c is None else c.params,
            "mult_adds": None if c is None else c.mult_adds,
            "train_seconds": train_seconds,
            "evaluator_epochs": evaluator_epochs,
            "classifier_epochs": training.classifier_epochs,
            "switch_epochs": training.switch_epochs,
            "threads": threads,
            "env": env_fingerprint(threads),
            "git_commit": commit,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "cell_id": cell_id(spec.name),
            "hp_hash": spec_hp_hash(spec),
        }
        for k in KS
    ]


@dataclass(frozen=True)
class Stage2:
    """The stage-2 post-hoc accuracies to compare with; None when the environment differs."""

    values: dict[tuple[str, float, int, int], float] | None  # (candidate, lr, seed, k)

    def mismatches(self, spec: RobustSpec, posthoc: dict[int, float]) -> list[str]:
        if self.values is None or spec.lr is None:
            return []
        out = []
        for k in KS:
            old = self.values.get((spec.name, spec.lr, spec.seed, k))
            if old is not None and old != posthoc[k]:
                out.append(
                    f"{spec.name} seed {spec.seed} k {k}: post-hoc accuracy {posthoc[k]!r} "
                    f"differs from stage 2 {old!r}"
                )
        return out


def stage2_of(
    records: Sequence[Record],
    threads: int,
    training: Training = Training(),  # noqa: B008  # frozen
) -> Stage2:
    """Stage-2 values of this thread count, if they were made in this environment (decision 8).

    Only records trained with the same epochs count, so a smoke run is compared with nothing.
    """
    test = [
        r
        for r in records
        if r["stage"] == "test"
        and int(r["threads"]) == threads
        and int(r.get("classifier_epochs", Training.classifier_epochs))
        == training.classifier_epochs
        and int(r.get("switch_epochs", Training.switch_epochs)) == training.switch_epochs
    ]
    here = env_fingerprint(threads)
    envs = {str(r["env"]) for r in test}
    if test and envs != {here}:
        logger.warning(
            "stage-2 records come from %s, this is %s: post-hoc accuracy not compared",
            ", ".join(sorted(envs)),
            here,
        )
        return Stage2(None)
    return Stage2(
        {
            (r["candidate"], float(r["lr"]), int(r["seed"]), int(r["k"])): float(r["value"])
            for r in test
        }
    )


def robust_specs(chosen: dict[str, float], seeds: Sequence[int]) -> list[RobustSpec]:
    """The reserved rows first in every seed, then the candidates in the given order."""
    return [
        spec
        for seed in seeds
        for spec in (
            *(RobustSpec(name, seed, None) for name in RESERVED),
            *(RobustSpec(name, seed, lr) for name, lr in chosen.items()),
        )
    ]


def pending(specs: Sequence[RobustSpec], threads: int, path: Path, force: bool) -> list[RobustSpec]:
    if force:
        return list(specs)
    done = done_keys(path)
    return [s for s in specs if (cell_id(s.name), spec_hp_hash(s), s.seed, threads) not in done]


def load_models(evaluator_epochs: int, force: bool, directory: Path = EVALUATOR_DIR) -> Models:
    main, alt = (
        load_or_train_evaluator(s, evaluator_epochs, force, directory) for s in EVALUATOR_SEEDS
    )
    return Models(main, alt, BinarizedTestClassifier(label_a=3, label_b=8).eval())


def run_robust(
    candidates: Sequence[str],
    *,
    seeds: Sequence[int],
    threads: int,
    results: Path = RESULTS_FILE,
    robust: Path = ROBUST_FILE,
    force: bool = False,
    training: Training = Training(),  # noqa: B008  # frozen
    evaluator_epochs: int = EVALUATOR_EPOCHS,
    evaluator_dir: Path = EVALUATOR_DIR,
) -> list[str]:
    """Score the candidates and the reserved rows for `seeds`; returns the errors."""
    with quiet_console():
        return _run_robust(
            candidates,
            seeds,
            threads,
            results,
            robust,
            force,
            training,
            evaluator_epochs,
            evaluator_dir,
        )


def _run_robust(
    candidates: Sequence[str],
    seeds: Sequence[int],
    threads: int,
    results: Path,
    robust: Path,
    force: bool,
    training: Training,
    evaluator_epochs: int,
    evaluator_dir: Path,
) -> list[str]:
    arch = [r for r in read_records(results) if int(r["threads"]) == threads]
    chosen = chosen_lrs(arch, candidates)
    errors = [
        f"{c}: no learning rate chosen in stage 1 (val) of {results} at {threads} threads; "
        "run bif-importance-network --stages val first"
        for c in candidates
        if c not in chosen
    ]
    for e in errors:
        logger.warning("%s", e)
    specs = robust_specs({c: chosen[c] for c in candidates if c in chosen}, seeds)
    todo = pending(specs, threads, robust, force)
    if len(specs) > len(todo):
        logger.info("%d runs already in %s, skipped", len(specs) - len(todo), robust)
    if not todo:
        logger.info("nothing to run")
        return errors
    stage2 = stage2_of(arch, threads, training)
    commit = git_commit()
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        models = load_models(evaluator_epochs, force, evaluator_dir)
        logger.info("%d runs, threads=%d, env=%s", len(todo), threads, env_fingerprint(threads))
        for seed in sorted({s.seed for s in todo}, key=[s.seed for s in todo].index):
            group = [s for s in todo if s.seed == seed]
            errors += _run_seed(
                group, models, stage2, threads, commit, training, evaluator_epochs, robust
            )
    finally:
        torch.set_num_threads(torch_threads)
    return errors


def _run_seed(
    group: list[RobustSpec],
    models: Models,
    stage2: Stage2,
    threads: int,
    commit: str,
    training: Training,
    evaluator_epochs: int,
    robust: Path,
) -> list[str]:
    """The runs of one seed: g is trained once, before the first of them."""
    errors: list[str] = []
    shared = train_shared_g(
        group[0].seed,
        False,
        classifier_epochs=training.classifier_epochs,
        switch_epochs=training.switch_epochs,
    )
    for spec in group:
        label = f"{spec.name} seed {spec.seed}"
        try:
            if spec.lr is None:
                measures = score_reserved(shared, spec.name, models)
                seconds = None
            else:
                trained = train_candidate(shared, spec.name, spec.lr)
                measures, posthoc = score_candidate(shared, trained, models)
                seconds = trained.train_seconds
                errors += stage2.mismatches(spec, posthoc)
        except (Exception, SystemExit) as e:
            errors.append(f"{label}: {e!r}")
            logger.warning("run failed: %s: %r", label, e)
            continue
        append_records(
            records_of(spec, measures, threads, commit, training, evaluator_epochs, seconds),
            robust,
        )
        logger.info("%s done", label)
    return errors
