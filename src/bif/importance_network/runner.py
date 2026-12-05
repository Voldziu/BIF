"""Runs of the importance-network experiment: records, resume and the two stages (decision 9).

A run is (candidate, lr, stage, seed); it writes one record per k. Runs sharing (stage, seed)
form a group that trains model g once (`core.train_shared_g`) and gives every candidate a copy.
Records go through `bif.reproduce.store` with a path of their own, so resume works as in
`bif-reproduce`: the key is (cell_id, hp_hash, seed, threads).
"""

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path
from queue import Empty, Queue
from typing import Any

import torch

from bif.importance_network.analysis import chosen_lrs
from bif.importance_network.core import (
    KS,
    CandidateResult,
    SharedG,
    run_candidate,
    run_paper_row,
    train_shared_g,
)
from bif.importance_network.specs import (
    TEST_SEEDS,
    RunSpec,
    Stage,
    paper_specs,
    stage1_specs,
    stage2_specs,
)
from bif.mnist.importance_networks import cost
from bif.paths import OUTPUTS_DIR
from bif.reproduce.runner import git_commit, prefetch_mnist
from bif.reproduce.store import append_records, done_keys, hp_hash, read_records
from bif.utils.env import env_fingerprint
from bif.utils.logger import ROOT_LOGGER_NAME, get_logger

logger = get_logger(__name__)

RESULTS_FILE = OUTPUTS_DIR / "importance-network" / "results.jsonl"
CELL_PREFIX = "importance-network"
STAGES: tuple[Stage, ...] = ("val", "test", "paper")

Record = dict[str, Any]


@dataclass(frozen=True)
class Training:
    """Epochs of g and of the importance network; anything but the defaults is a smoke run."""

    classifier_epochs: int = 10
    switch_epochs: int = 10


@dataclass
class GroupResult:
    runs: list[list[Record]] = field(default_factory=list)  # the records of each finished run
    errors: list[str] = field(default_factory=list)


# receives the records of one finished run; the parent stores them at once
Sink = Callable[[list[Record]], None]
# runs a group, passing every finished run to the sink as it ends: `run_group` or a fake in tests
Worker = Callable[[list[RunSpec], int, str, Training, Sink], GroupResult]
_POLL_SECONDS = 1.0  # how often the parent of a pool stores the runs its workers sent


class _ConsoleFilter(logging.Filter):
    """Console shows bif.importance_network at INFO and everything else from WARNING."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.name.startswith(f"{ROOT_LOGGER_NAME}.importance_network") or (
            record.levelno >= logging.WARNING
        )


@contextmanager
def quiet_console() -> Iterator[None]:
    """As `bif.reproduce.runner.quiet_console`, but only while the block runs.

    The two filters reject each other's INFO records, so a filter left behind would mute
    bif.reproduce later in the same process (e.g. pytest's shared capture handler).
    """
    added: list[tuple[logging.Handler, _ConsoleFilter]] = []
    for handler in logging.getLogger(ROOT_LOGGER_NAME).handlers:
        if not isinstance(handler, logging.FileHandler) and not any(
            isinstance(f, _ConsoleFilter) for f in handler.filters
        ):
            f = _ConsoleFilter()
            handler.addFilter(f)
            added.append((handler, f))
    try:
        yield
    finally:
        for handler, f in added:
            handler.removeFilter(f)


def cell_id(spec: RunSpec) -> str:
    return f"{CELL_PREFIX}/{spec.stage}/{spec.candidate}"


def spec_hp_hash(spec: RunSpec) -> str:
    return hp_hash({"lr": spec.lr})


def _label(spec: RunSpec) -> str:
    return f"{spec.stage} {spec.candidate} lr {spec.lr:g} seed {spec.seed}"


def _record(
    spec: RunSpec,
    k: int,
    value: float,
    threads: int,
    commit: str,
    *,
    train_seconds: float,
    epoch_losses: list[float],
    leak: float | None,
    training: Training,
) -> Record:
    c = cost(spec.candidate)
    return {
        "candidate": spec.candidate,
        "lr": spec.lr,
        "stage": spec.stage,
        "seed": spec.seed,
        "k": k,
        "value": value,
        "params": c.params,
        "mult_adds": c.mult_adds,
        "train_seconds": train_seconds,
        "epoch_losses": epoch_losses,
        "leak": leak,
        "classifier_epochs": training.classifier_epochs,
        "switch_epochs": training.switch_epochs,
        "threads": threads,
        "env": env_fingerprint(threads),
        "git_commit": commit,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "cell_id": cell_id(spec),
        "hp_hash": spec_hp_hash(spec),
    }


def candidate_records(
    spec: RunSpec, result: CandidateResult, threads: int, commit: str, training: Training
) -> list[Record]:
    return [
        _record(
            spec,
            k,
            result.accuracies[k],
            threads,
            commit,
            train_seconds=result.train_seconds,
            epoch_losses=result.epoch_losses,
            leak=result.leak[k],
            training=training,
        )
        for k in KS
    ]


def paper_records(
    spec: RunSpec, accuracies: dict[int, float], seconds: float, threads: int, commit: str
) -> list[Record]:
    """The paper row: `do_featimp_exp` gives no leak or losses, and `seconds` is the whole run."""
    return [
        _record(
            spec,
            k,
            accuracies[k],
            threads,
            commit,
            train_seconds=seconds,
            epoch_losses=[],
            leak=None,
            training=Training(),  # the bif-mnist defaults, whatever the series uses
        )
        for k in KS
    ]


def group_specs(specs: Sequence[RunSpec]) -> list[list[RunSpec]]:
    """One group per (stage, seed), in order of first appearance: g is trained once per group."""
    groups: dict[tuple[str, int], list[RunSpec]] = {}
    for s in specs:
        groups.setdefault((s.stage, s.seed), []).append(s)
    return list(groups.values())


def pending(specs: Sequence[RunSpec], threads: int, results: Path, force: bool) -> list[RunSpec]:
    if force:
        return list(specs)
    done = done_keys(results)
    return [s for s in specs if (cell_id(s), spec_hp_hash(s), s.seed, threads) not in done]


def _run_one(
    spec: RunSpec, shared: Callable[[], SharedG], threads: int, commit: str, training: Training
) -> list[Record]:
    if spec.stage == "paper":
        start = time.perf_counter()
        accs = run_paper_row(spec.seed)
        return paper_records(spec, accs, time.perf_counter() - start, threads, commit)
    result = run_candidate(shared(), spec.candidate, spec.lr)
    return candidate_records(spec, result, threads, commit, training)


def run_group(
    specs: list[RunSpec],
    threads: int,
    commit: str,
    training: Training,
    on_run: Sink | None = None,
) -> GroupResult:
    """Worker entry point: the runs of one (stage, seed), g trained on first need.

    `on_run` receives the records of every finished run as it ends, so the caller can store it
    before the group is over. A failed run is reported and not stored, so a rerun tries it again.
    """
    with quiet_console():
        return _run_group(specs, threads, commit, training, on_run)


def _run_group(
    specs: list[RunSpec],
    threads: int,
    commit: str,
    training: Training,
    on_run: Sink | None,
) -> GroupResult:
    torch.set_num_threads(threads)
    result = GroupResult()
    cache: list[SharedG] = []

    def shared() -> SharedG:
        if not cache:
            s = specs[0]
            cache.append(
                train_shared_g(
                    s.seed,
                    s.stage == "val",
                    classifier_epochs=training.classifier_epochs,
                    switch_epochs=training.switch_epochs,
                )
            )
        return cache[0]

    for spec in specs:
        try:
            records = _run_one(spec, shared, threads, commit, training)
        except (Exception, SystemExit) as e:
            result.errors.append(f"{_label(spec)}: {e!r}")
            logger.warning("run failed: %s: %r", _label(spec), e)
            continue
        result.runs.append(records)
        if on_run is not None:
            on_run(records)
    return result


def execute(
    specs: Sequence[RunSpec],
    jobs: int,
    threads: int,
    results: Path = RESULTS_FILE,
    force: bool = False,
    training: Training = Training(),  # noqa: B008  # frozen
    worker: Worker | None = None,
) -> list[str]:
    """Run the pending specs, largest groups first; returns the errors.

    Records are appended by this process only, all records of a run together, as soon as the
    run ends. With `jobs > 1` every group runs in a fresh spawned process, which sends each
    finished run through a queue; with `jobs <= 1` the groups run here.
    """
    with quiet_console():
        return _execute(specs, jobs, threads, results, force, training, worker)


def _execute(
    specs: Sequence[RunSpec],
    jobs: int,
    threads: int,
    results: Path,
    force: bool,
    training: Training,
    worker: Worker | None,
) -> list[str]:
    todo = pending(specs, threads, results, force)
    skipped = len(specs) - len(todo)
    if skipped:
        logger.info("%d runs already in %s, skipped", skipped, results)
    groups = sorted(group_specs(todo), key=len, reverse=True)  # stable: ties keep spec order
    if not groups:
        logger.info("nothing to run")
        return []
    commit = git_commit()
    logger.info(
        "%d runs in %d groups, jobs=%d, threads per job=%d, env=%s",
        len(todo),
        len(groups),
        jobs,
        threads,
        env_fingerprint(threads),
    )
    if jobs <= 1:
        return _run_sequential(groups, worker or run_group, threads, commit, training, results)
    prefetch_mnist()  # before the workers start, so they do not download it at once
    return _run_pool(groups, worker or run_group, jobs, threads, commit, training, results)


def _run_sequential(
    groups: list[list[RunSpec]],
    worker: Worker,
    threads: int,
    commit: str,
    training: Training,
    results: Path,
) -> list[str]:
    errors: list[str] = []
    torch_threads = torch.get_num_threads()
    try:
        for i, g in enumerate(groups):
            logger.info("group %d/%d: %s seed %d, %d runs", i + 1, len(groups), *_head(g))
            res = worker(g, threads, commit, training, lambda r: append_records(r, results))
            errors += res.errors
    finally:
        torch.set_num_threads(torch_threads)
    return errors


def _head(group: list[RunSpec]) -> tuple[str, int, int]:
    return group[0].stage, group[0].seed, len(group)


def _run_key(spec: RunSpec) -> tuple[str, str, int]:
    return cell_id(spec), spec_hp_hash(spec), spec.seed


def _streamed(
    worker: Worker,
    specs: list[RunSpec],
    threads: int,
    commit: str,
    training: Training,
    queue: "Queue[list[Record]]",
) -> GroupResult:
    """Pool task: the worker sends each finished run to the parent through `queue`."""
    return worker(specs, threads, commit, training, queue.put)


def _store_sent(queue: "Queue[list[Record]]", results: Path, stored: set[Any]) -> None:
    """Append every run the workers have sent so far; `stored` collects their run keys."""
    while True:
        try:
            records = queue.get_nowait()
        except Empty:
            return
        append_records(records, results)
        r = records[0]
        stored.add((r["cell_id"], r["hp_hash"], int(r["seed"])))


def _run_pool(
    groups: list[list[RunSpec]],
    worker: Worker,
    jobs: int,
    threads: int,
    commit: str,
    training: Training,
    results: Path,
) -> list[str]:
    errors: list[str] = []
    stored: set[Any] = set()
    start = time.perf_counter()
    ctx = get_context("spawn")
    with ctx.Manager() as manager, ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as pool:
        queue: Queue[list[Record]] = manager.Queue()
        futures: dict[Future[GroupResult], list[RunSpec]] = {
            pool.submit(_streamed, worker, g, threads, commit, training, queue): g for g in groups
        }
        finished = 0
        try:
            while futures:
                done, _ = wait(futures, timeout=_POLL_SECONDS, return_when=FIRST_COMPLETED)
                # a run is sent before its worker returns, so this holds every run of `done`
                _store_sent(queue, results, stored)
                for fut in done:
                    g = futures.pop(fut)
                    finished += 1
                    try:
                        errors += fut.result().errors
                    except Exception as e:  # a crashed worker or an unpicklable result
                        errors += [f"{_label(s)}: {e!r}" for s in g if _run_key(s) not in stored]
                    logger.info(
                        "group %s seed %d done (%d of %d runs stored); %d/%d groups, %.0f s",
                        g[0].stage,
                        g[0].seed,
                        sum(_run_key(s) in stored for s in g),
                        len(g),
                        finished,
                        len(groups),
                        time.perf_counter() - start,
                    )
        finally:
            _store_sent(queue, results, stored)  # also when the parent is interrupted
    return errors


def stage2_from_results(
    results: Path, candidates: Sequence[str], threads: int, seeds: Sequence[int]
) -> list[RunSpec]:
    """Stage-2 specs at the learning rates chosen from the stage-1 records of this thread count.

    A candidate whose grid is incomplete (a run missing or failed) has no stage 2, with a warning.
    """
    records = [r for r in read_records(results) if int(r["threads"]) == threads]
    chosen = chosen_lrs(records, candidates)
    for c in candidates:
        if c not in chosen:
            logger.warning("%s: validation grid incomplete, stage 2 skipped", c)
        else:
            logger.info("%s: chosen lr %g", c, chosen[c])
    return stage2_specs(chosen, seeds)


def run_experiment(
    candidates: Sequence[str],
    *,
    test_seeds: Sequence[int] = TEST_SEEDS,
    stages: Sequence[Stage] = STAGES,
    jobs: int,
    threads: int,
    results: Path = RESULTS_FILE,
    force: bool = False,
    training: Training = Training(),  # noqa: B008  # frozen
    worker: Worker | None = None,
) -> list[str]:
    """Stage 1, then stage 2 (chosen from the results file) together with the paper row."""
    errors: list[str] = []
    if "val" in stages:
        logger.info("stage 1: learning-rate grid on the validation split")
        errors += execute(stage1_specs(candidates), jobs, threads, results, force, training, worker)
    final: list[RunSpec] = []
    if "test" in stages:
        final += stage2_from_results(results, candidates, threads, test_seeds)
    if "paper" in stages:
        final += paper_specs(test_seeds)
    if final:
        logger.info("stage 2 and the paper row: %d runs", len(final))
        errors += execute(final, jobs, threads, results, force, training, worker)
    return errors
