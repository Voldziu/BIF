"""Runs of BIF cells: one process per group of runs that share switch checkpoints."""

import json
import logging
import math
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from datetime import UTC, datetime
from multiprocessing import get_context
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
from bif.reproduce.store import RESULTS_FILE, append_records, done_keys, hp_hash
from bif.run import NonFiniteSwitchesError, build_args, run_multi_k
from bif.utils.env import env_fingerprint
from bif.utils.logger import ROOT_LOGGER_NAME, get_logger
from bif.utils.seed import set_seed

logger = get_logger(__name__)

FAILURE_NONFINITE = "nonfinite_switches"
SWITCH_KEYS = {"switch_nn", "point_estimate", "kl_term"}
MAX_POOL_ROUNDS = 3  # a pool broken by a dying worker is replaced at most twice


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


def run_spec(spec: RunSpec, threads: int, commit: str) -> list[dict[str, Any]]:
    """One run of a cell for one seed; every k is evaluated on the same trained switches."""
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
        values = run_multi_k(args, ks)
    except NonFiniteSwitchesError as e:
        return _failed_records(spec, threads, commit, str(e))
    if values is None:
        raise RuntimeError(f"{cell.cell_id}: switches were not tested")
    records = [_record(spec, k if cell.ks else None, v, threads, commit) for k, v in values.items()]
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
    """Worker entry point: runs specs one after another (they may share checkpoint files)."""
    quiet_console()
    torch.set_num_threads(threads)
    result = GroupResult()
    for spec in specs:
        try:
            result.records.extend(run_spec(spec, threads, commit))
        except (Exception, SystemExit) as e:  # bif.run reports some errors via sys.exit
            result.errors.append(f"{spec.cell.cell_id} seed {spec.seed} [{spec.hp_hash}]: {e!r}")
    return result


def group_runs(specs: list[RunSpec]) -> list[list[RunSpec]]:
    """Runs of one dataset and seed with the same non-switch hyperparameters share a group.

    Local variants differing only in point_estimate/kl_term write the same checkpoint file,
    so they must run sequentially in one process.
    """
    groups: dict[str, list[RunSpec]] = defaultdict(list)
    for s in specs:
        rest = {k: v for k, v in s.hparams.items() if k not in SWITCH_KEYS}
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


def execute(
    specs: list[RunSpec],
    jobs: int,
    threads: int,
    mnist_jobs: int,
    results: Path = RESULTS_FILE,
    force: bool = False,
    worker: Callable[[list[RunSpec], int, str], GroupResult] | None = None,
) -> list[str]:
    """Run all pending specs; records are appended by this (main) process only. Returns errors.

    A worker process that dies breaks its whole pool and fails every pending future with
    `BrokenProcessPool`; those groups are retried in a fresh pool (`MAX_POOL_ROUNDS` in all),
    so one crash does not cost the rest of the series.
    """
    work = run_group if worker is None else worker
    quiet_console()
    todo = pending(specs, threads, results, force)
    skipped = len(specs) - len(todo)
    if skipped:
        logger.info("%d runs already in %s, skipped", skipped, results)
    groups = group_runs(todo)
    if not groups:
        logger.info("nothing to run")
        return []
    if any(s.cell.table == "mnist" for s in todo):
        prefetch_mnist()
    commit = git_commit()
    logger.info(
        "%d runs in %d groups, jobs=%d, threads per job=%d, env=%s",
        len(todo),
        len(groups),
        jobs,
        threads,
        env_fingerprint(threads),
    )
    errors: list[str] = []
    start = time.time()

    def finish(i: int, res: GroupResult) -> None:
        append_records(res.records, results)
        errors.extend(res.errors)
        for err in res.errors:
            logger.warning("run failed: %s", err)
        elapsed = time.time() - start
        eta = elapsed / i * (len(groups) - i)
        logger.info(
            "group %d/%d done (%d records), elapsed %.0f s, eta %.0f s",
            i,
            len(groups),
            len(res.records),
            elapsed,
            eta,
        )

    if jobs <= 1:
        torch_threads = torch.get_num_threads()
        try:
            for i, g in enumerate(groups, start=1):
                finish(i, work(g, threads, commit))
        finally:
            torch.set_num_threads(torch_threads)
        return errors

    ctx = get_context("spawn")
    todo_groups = list(groups)
    done = 0
    for round_ in range(1, MAX_POOL_ROUNDS + 1):
        retry: list[list[RunSpec]] = []
        mnist_groups = [g for g in todo_groups if g[0].cell.table == "mnist"]
        tab_groups = [g for g in todo_groups if g[0].cell.table != "mnist"]
        with (
            ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as tab_pool,
            ProcessPoolExecutor(max_workers=max(1, mnist_jobs), mp_context=ctx) as mnist_pool,
        ):
            futures: dict[Future[GroupResult], list[RunSpec]] = {
                tab_pool.submit(work, g, threads, commit): g for g in tab_groups
            }
            futures.update({mnist_pool.submit(work, g, threads, commit): g for g in mnist_groups})
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                except BrokenProcessPool as e:
                    if round_ < MAX_POOL_ROUNDS:
                        retry.append(futures[fut])
                        continue
                    res = GroupResult(errors=[_group_error(futures[fut], f"worker crashed: {e!r}")])
                except Exception as e:  # e.g. an unpicklable result
                    res = GroupResult(errors=[_group_error(futures[fut], repr(e))])
                done += 1
                finish(done, res)
        if not retry:
            break
        logger.warning(
            "a worker process died; retrying %d groups in a fresh pool (round %d/%d)",
            len(retry),
            round_ + 1,
            MAX_POOL_ROUNDS,
        )
        todo_groups = retry
    return errors


def _group_error(group: list[RunSpec], message: str) -> str:
    cells = ", ".join(f"{s.cell.cell_id} seed {s.seed} [{s.hp_hash}]" for s in group)
    return f"{cells}: {message}"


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
