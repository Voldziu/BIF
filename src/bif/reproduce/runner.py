"""Runs of BIF cells: one process per group of runs that share switch checkpoints."""

import json
import logging
import math
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from datetime import UTC, datetime
from multiprocessing import get_context, parent_process
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from bif.checkpoints import G_CHECKPOINTS
from bif.featimp import seed_suffix
from bif.mnist.switch_mnist_featimp import do_featimp_exp
from bif.mnist.switch_mnist_featimp import make_parser as make_mnist_parser
from bif.paths import DATA_DIR, OUTPUTS_DIR, ROOT
from bif.reproduce.cells import SYN_GLOBAL, Cell
from bif.reproduce.leak import label_leak, true_features
from bif.reproduce.memory import (
    DEFAULT_BUDGET_FRACTION,
    default_budget_gb,
    estimate_gb,
    order_groups,
    peak_rss_mb,
    physical_ram_gb,
)
from bif.reproduce.store import RESULTS_FILE, append_records, done_keys, hp_hash
from bif.run import (
    NonFiniteSwitchesError,
    build_args,
    compute_switches,
    evaluate,
    run_multi_k,
)
from bif.utils.env import env_fingerprint
from bif.utils.logger import ROOT_LOGGER_NAME, get_logger
from bif.utils.seed import set_seed

logger = get_logger(__name__)

FAILURE_NONFINITE = "nonfinite_switches"
SWITCH_KEYS = {"switch_nn", "point_estimate", "kl_term"}
# hyperparameters missing from the name of the switch checkpoint (`featimp.train_switches`):
# runs that differ only in them write the same file, so they share a group
SHARED_CHECKPOINT_KEYS = SWITCH_KEYS | {"split"}
# attempts of a group whose worker process dies
MAX_POOL_ROUNDS = 3


@dataclass(frozen=True)
class RunSpec:
    cell: Cell
    hparams: dict[str, Any]
    seed: int
    hp_source: str = "base"  # "base" or "grid"

    @property
    def hp_hash(self) -> str:
        return hp_hash(self.hparams)


@dataclass
class GroupResult:
    records: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


# runs a group: (specs, threads, commit) -> result; `run_group` or a fake in tests
Worker = Callable[[list[RunSpec], int, str], GroupResult]


class _ConsoleFilter(logging.Filter):
    """Console shows bif.reproduce at INFO and everything else from WARNING (file keeps all)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.name.startswith(f"{ROOT_LOGGER_NAME}.reproduce") or (
            record.levelno >= logging.WARNING
        )


def quiet_console() -> None:
    for handler in logging.getLogger(ROOT_LOGGER_NAME).handlers:
        if not isinstance(handler, logging.FileHandler) and not any(
            isinstance(f, _ConsoleFilter) for f in handler.filters
        ):
            handler.addFilter(_ConsoleFilter())


def git_commit() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def dirichlet_summary(args: Any) -> dict[str, Any]:
    """Mean and std of the learned global Dirichlet over feature importance (Fig. 2)."""
    path = (
        OUTPUTS_DIR
        / "checkpoints_bif"
        / (
            f"switches_{args.dataset}_batch_{args.batch}_lr_{args.lr}_epochs_{args.epochs}"
            f"_alpha_{args.alpha}{seed_suffix(args)}.pt"
        )
    )
    phi = F.softplus(torch.load(path)["parameter"].detach())
    total = phi.sum()
    mean = phi / total
    std = torch.sqrt(mean * (1 - mean) / (total + 1))
    return {
        "mean": [float(x) for x in mean],
        "std": [float(x) for x in std],
        "sum_std": float(std.sum()),
    }


def _record(
    spec: RunSpec, k: int | None, value: float | None, threads: int, commit: str
) -> dict[str, Any]:
    """One result record; `value` is None for a failed run (see `_failed_records`)."""
    return {
        "cell_id": spec.cell.cell_id,
        "table": spec.cell.table,
        "dataset": spec.cell.dataset,
        "variant": spec.cell.variant,
        "metric": spec.cell.metric,
        "k": k,
        "seed": spec.seed,
        "value": value,
        "hparams": spec.hparams,
        "hp_hash": spec.hp_hash,
        "hp_source": spec.hp_source,
        "g_checkpoint": G_CHECKPOINTS.get(spec.cell.dataset),  # None for MNIST
        "threads": threads,
        "env": env_fingerprint(threads),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
    }


def run_with_leak(args: Any, ks: list[int]) -> tuple[dict[int, float], dict[str, float]] | None:
    """`run_multi_k` plus the label leak of the switches (`bif.reproduce.leak`); None untested.

    The same calls as `run_multi_k`. The leak is computed after the metrics and draws no random
    numbers, so the metric values are the same as there.
    """
    sw = compute_switches(args)
    if sw is None:
        return None
    values = {k: evaluate(args, sw, k) for k in ks}
    n, d = sw.S.shape
    leak, leak_truth = label_leak(
        sw.S, sw.ytst, true_features(args.dataset, (n, d), sw.datatypes_tst)
    )
    return values, {"leak": leak, "leak_truth": leak_truth}


def run_spec(spec: RunSpec, threads: int, commit: str) -> list[dict[str, Any]]:
    """One run of a cell for one seed; every k is evaluated on the same trained switches.

    Records of local Table 1 cells (inst-samp and inst-pe, also with the validation split) carry
    the label leak of the switches, `leak` and `leak_truth`; a failed run has neither.
    """
    cell = spec.cell
    if cell.table == "mnist":
        ar = make_mnist_parser().parse_args([])
        for key, value in spec.hparams.items():
            setattr(ar, key, value)
        ar.no_cuda = True
        ar.seed = spec.seed
        ar.select_k = ",".join(str(k) for k in cell.ks)
        set_seed(spec.seed)
        accs = do_featimp_exp(ar)
        return [_record(spec, k, a, threads, commit) for k, a in zip(cell.ks, accs, strict=True)]

    args = build_args({**spec.hparams, "dataset": cell.dataset, "seed": spec.seed})
    ks = cell.ks or [args.ktop_real]
    try:
        if cell.table == "table1" and args.switch_nn:
            result = run_with_leak(args, ks)
        else:
            values = run_multi_k(args, ks)
            result = None if values is None else (values, {})
    except NonFiniteSwitchesError as e:
        return _failed_records(spec, threads, commit, str(e))
    if result is None:
        raise RuntimeError(f"{cell.cell_id}: switches were not tested")
    values, leak = result
    records = [
        {**_record(spec, k if cell.ks else None, v, threads, commit), **leak}
        for k, v in values.items()
    ]
    if cell.table == "table1" and cell.dataset in SYN_GLOBAL and not args.switch_nn:
        summary = dirichlet_summary(args)
        for r in records:
            r["dirichlet"] = summary
    return records


def _failed_records(spec: RunSpec, threads: int, commit: str, detail: str) -> list[dict[str, Any]]:
    """A run whose switches are NaN/inf: one record per k, without a value.

    It is a result like any other (resume skips it, `--force` recomputes it), so a
    deterministic failure is not retried on every invocation.
    """
    logger.warning("%s seed %s [%s]: %s", spec.cell.cell_id, spec.seed, spec.hp_hash, detail)
    records = []
    for k in spec.cell.k_values:
        r = _record(spec, k, None, threads, commit)
        r["failure"] = FAILURE_NONFINITE
        r["failure_detail"] = detail
        records.append(r)
    return records


def run_group(specs: list[RunSpec], threads: int, commit: str) -> GroupResult:
    """Worker entry point: runs specs one after another (they may share checkpoint files).

    Every record gets the wall time of the whole group, `group_seconds`, and the peak RSS
    of its process, `group_max_rss_mb` (MB = 2**20 bytes). `execute` runs every group in a
    fresh process of its own, so the peak is the group's own; in the main process
    (`--jobs 1`) it would include earlier groups, so it is None there.
    """
    start = time.perf_counter()
    quiet_console()
    torch.set_num_threads(threads)
    result = GroupResult()
    for spec in specs:
        try:
            result.records.extend(run_spec(spec, threads, commit))
        except (Exception, SystemExit) as e:  # bif.run reports some errors via sys.exit
            result.errors.append(f"{spec.cell.cell_id} seed {spec.seed} [{spec.hp_hash}]: {e!r}")
    seconds = time.perf_counter() - start
    rss = peak_rss_mb() if parent_process() is not None else None
    for r in result.records:
        r["group_seconds"] = seconds
        r["group_max_rss_mb"] = rss
    return result


def group_runs(specs: list[RunSpec]) -> list[list[RunSpec]]:
    """Runs of one dataset and seed with the same non-switch hyperparameters share a group.

    Local variants differing only in point_estimate/kl_term (or in the validation split) write
    the same checkpoint file, so they must run sequentially in one process.
    """
    groups: dict[str, list[RunSpec]] = defaultdict(list)
    for s in specs:
        rest = {k: v for k, v in s.hparams.items() if k not in SHARED_CHECKPOINT_KEYS}
        key = json.dumps([s.cell.dataset, s.seed, rest], sort_keys=True)
        groups[key].append(s)
    return list(groups.values())


def pending(specs: list[RunSpec], threads: int, results: Path, force: bool) -> list[RunSpec]:
    if force:
        return specs
    done = done_keys(results)
    return [s for s in specs if (s.cell.cell_id, s.hp_hash, s.seed, threads) not in done]


def prefetch_mnist() -> None:
    from torchvision import datasets

    for train in (True, False):
        datasets.MNIST(DATA_DIR, train=train, download=True)


@dataclass(eq=False)
class _Group:
    """A group of runs in the queue or in flight."""

    specs: list[RunSpec]
    gb: float  # estimated peak RAM of its process
    rank: int  # place in the LPT order
    attempts: int = 0

    @property
    def mnist(self) -> bool:
        return self.specs[0].cell.table == "mnist"

    @property
    def label(self) -> str:
        return _runs_label(self.specs)


@dataclass
class _Series:
    """Progress of one `execute` call: errors and the most groups and GB in flight at once."""

    total: int
    jobs: int
    budget: float
    results: Path
    errors: list[str] = field(default_factory=list)
    finished: int = 0
    max_groups: int = 0
    max_gb: float = 0.0
    t0: float = field(default_factory=time.perf_counter)

    def start(self, group: _Group, in_flight: list[_Group]) -> None:
        """Logs a group that has just started; `in_flight` includes it."""
        gb = sum(g.gb for g in in_flight)
        self.max_groups = max(self.max_groups, len(in_flight))
        self.max_gb = max(self.max_gb, gb)
        if group.gb > self.budget:
            logger.warning(
                "%s: estimate %.1f GB exceeds the memory budget %.1f GB, the group runs alone",
                group.label,
                group.gb,
                self.budget,
            )
        logger.info(
            "group %d/%d started%s: %s; estimate %.1f GB, "
            "in flight: %d of %d jobs, %.1f of %.1f GB",
            group.rank + 1,
            self.total,
            f" (attempt {group.attempts})" if group.attempts > 1 else "",
            group.label,
            group.gb,
            len(in_flight),
            self.jobs,
            gb,
            self.budget,
        )

    def finish(self, group: _Group, res: GroupResult) -> None:
        append_records(res.records, self.results)
        self.errors.extend(res.errors)
        for err in res.errors:
            logger.warning("run failed: %s", err)
        rss = [r["group_max_rss_mb"] for r in res.records if r.get("group_max_rss_mb") is not None]
        if rss and max(rss) / 1024 > group.gb:
            logger.warning(
                "%s: peak RSS %.2f GB exceeds the estimate %.2f GB",
                group.label,
                max(rss) / 1024,
                group.gb,
            )
        self.finished += 1
        elapsed = time.perf_counter() - self.t0
        logger.info(
            "group %d/%d done (%d records); %d/%d groups done, elapsed %.0f s, eta %.0f s",
            group.rank + 1,
            self.total,
            len(res.records),
            self.finished,
            self.total,
            elapsed,
            elapsed / self.finished * (self.total - self.finished),
        )

    def close(self) -> None:
        logger.info(
            "series done in %.0f s; peak in flight: %d of %d jobs, %.1f of %.1f GB (estimated)",
            time.perf_counter() - self.t0,
            self.max_groups,
            self.jobs,
            self.max_gb,
            self.budget,
        )


def execute(
    specs: list[RunSpec],
    jobs: int,
    threads: int,
    mnist_jobs: int,
    results: Path = RESULTS_FILE,
    force: bool = False,
    worker: Worker | None = None,
    *,
    mem_budget_gb: float | None = None,
) -> list[str]:
    """Run all pending specs, heaviest groups first; returns the errors.

    Records are appended by this (main) process only. With `jobs > 1` every group runs in a
    fresh spawned process. A group starts when its estimated peak RAM fits into what the
    groups in flight leave of `mem_budget_gb` (GB = 2**30 bytes; default:
    `DEFAULT_BUDGET_FRACTION` of physical RAM), with at most `jobs` groups and
    `max(1, mnist_jobs)` MNIST groups at once; a group estimated above the whole budget runs
    alone. `jobs <= 1` runs the groups in this process, in the same order.

    A group whose worker process dies (`BrokenProcessPool`) goes back to the queue, at most
    `MAX_POOL_ROUNDS` attempts in all, so one crash does not cost the rest of the series.
    """
    work = run_group if worker is None else worker
    quiet_console()
    todo = pending(specs, threads, results, force)
    skipped = len(specs) - len(todo)
    if skipped:
        logger.info("%d runs already in %s, skipped", skipped, results)
    groups = order_groups(group_runs(todo))
    if not groups:
        logger.info("nothing to run")
        return []
    if any(s.cell.table == "mnist" for s in todo):
        prefetch_mnist()
    commit = git_commit()
    budget = default_budget_gb() if mem_budget_gb is None else mem_budget_gb
    note = f" (default: {DEFAULT_BUDGET_FRACTION:.0%} of {physical_ram_gb():.1f} GB RAM)"
    logger.info(
        "%d runs in %d groups, jobs=%d, mnist-jobs=%d, threads per job=%d, "
        "memory budget %.1f GB%s, env=%s",
        len(todo),
        len(groups),
        jobs,
        mnist_jobs,
        threads,
        budget,
        note if mem_budget_gb is None else "",
        env_fingerprint(threads),
    )
    queue = [_Group(g, estimate_gb(g), rank) for rank, g in enumerate(groups)]
    series = _Series(len(queue), max(1, jobs), budget, results)
    if jobs <= 1:
        _run_sequential(queue, work, threads, commit, series)
    else:
        _run_pool(queue, work, jobs, threads, mnist_jobs, commit, series)
    series.close()
    return series.errors


def _run_sequential(
    queue: list[_Group], work: Worker, threads: int, commit: str, series: _Series
) -> None:
    torch_threads = torch.get_num_threads()
    try:
        for g in queue:
            g.attempts = 1
            series.start(g, [g])
            series.finish(g, work(g.specs, threads, commit))
    finally:
        torch.set_num_threads(torch_threads)


def _next_group(
    queue: list[_Group], in_flight: list[_Group], jobs: int, mnist_jobs: int, budget: float
) -> _Group | None:
    """The first queued group that may start next to the groups in flight, or None.

    A group may start while fewer than `jobs` groups are in flight (for an MNIST group also
    fewer than `max(1, mnist_jobs)` MNIST groups) and its estimate fits into what they leave
    of the budget. When nothing is in flight and no group fits, every queued group exceeds
    the whole budget, and the head of the queue runs alone.
    """
    if not queue or len(in_flight) >= jobs:
        return None
    free = budget - sum(g.gb for g in in_flight)
    mnist_full = sum(g.mnist for g in in_flight) >= max(1, mnist_jobs)
    for g in queue:
        if g.gb <= free and not (g.mnist and mnist_full):
            return g
    return None if in_flight else queue[0]


def _run_pool(
    queue: list[_Group],
    work: Worker,
    jobs: int,
    threads: int,
    mnist_jobs: int,
    commit: str,
    series: _Series,
) -> None:
    """Feeds the queue by hand; every group runs in a fresh process of its own executor.

    One single-process executor per group rather than one pool with `max_tasks_per_child=1`:
    such a pool tops itself up to `jobs` processes, and the idle ones hold torch (~0.4 GB
    each) outside the memory budget; a worker that dies would also break every group of a
    shared pool, while here only its own group fails and goes back to the queue.
    """
    ctx = get_context("spawn")
    in_flight: dict[Future[GroupResult], tuple[_Group, ProcessPoolExecutor]] = {}

    def running() -> list[_Group]:
        return [g for g, _ in in_flight.values()]

    try:
        while queue or in_flight:
            while (g := _next_group(queue, running(), jobs, mnist_jobs, series.budget)) is not None:
                queue.remove(g)
                g.attempts += 1
                executor = ProcessPoolExecutor(max_workers=1, mp_context=ctx)
                in_flight[executor.submit(work, g.specs, threads, commit)] = (g, executor)
                series.start(g, running())
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            retry: list[_Group] = []
            for fut in done:
                g, executor = in_flight.pop(fut)
                executor.shutdown()
                _collect(fut, g, series, retry)
            for g in retry:
                logger.warning(
                    "%s: the worker process died; back to the queue (attempt %d of %d done)",
                    g.label,
                    g.attempts,
                    MAX_POOL_ROUNDS,
                )
                queue.append(g)
            queue.sort(key=lambda g: g.rank)
    finally:  # only on an exception (e.g. Ctrl-C) is anything still in flight
        for _, executor in in_flight.values():
            executor.shutdown(wait=False, cancel_futures=True)


def _collect(fut: Future[GroupResult], group: _Group, series: _Series, retry: list[_Group]) -> None:
    """Records a finished group, or adds it to `retry` when its worker process died."""
    try:
        res = fut.result()
    except BrokenProcessPool as e:
        if group.attempts < MAX_POOL_ROUNDS:
            retry.append(group)
            return
        res = GroupResult(errors=[_group_error(group.specs, f"worker crashed: {e!r}")])
    except Exception as e:  # e.g. an unpicklable result
        res = GroupResult(errors=[_group_error(group.specs, repr(e))])
    series.finish(group, res)


def _runs_label(group: list[RunSpec]) -> str:
    return ", ".join(f"{s.cell.cell_id} seed {s.seed} [{s.hp_hash}]" for s in group)


def _group_error(group: list[RunSpec], message: str) -> str:
    return f"{_runs_label(group)}: {message}"


def default_jobs(threads: int) -> int:
    import os

    return max(1, (os.cpu_count() or 1) // max(1, threads))


def specs_for(
    cells: list[Cell], seeds: list[int], hparams: dict[str, dict[str, Any]]
) -> list[RunSpec]:
    return [RunSpec(c, hparams[c.cell_id], s) for c in cells for s in seeds]


def mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
