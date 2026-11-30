"""`bif-reproduce`: run the BIF cells of the paper, tune outlying or local cells, write the report."""

import argparse
import sys
from pathlib import Path

from bif.reproduce.cells import Cell, base_hparams, build_matrix, select_cells
from bif.reproduce.criterion import load_reference
from bif.reproduce.memory import DEFAULT_BUDGET_FRACTION
from bif.reproduce.oracle import (
    ORACLE_DATASETS,
    ORACLE_KS,
    compute_oracle,
    oracle_file,
    read_oracle,
    write_oracle,
)
from bif.reproduce.report import REPORT_FILE, render, write_report
from bif.reproduce.results import (
    VAL_GRID_SOURCE,
    VAL_SEEDS,
    VAL_SOURCE,
    grid_hparams,
    grid_winner,
    needs_tuning,
    val_grid_hparams,
    val_tunable,
    val_winner,
)
from bif.reproduce.runner import RunSpec, default_jobs, execute, git_commit, quiet_console
from bif.reproduce.store import RESULTS_FILE, read_records
from bif.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_THREADS = 2


def positive_gb(text: str) -> float:
    value = float(text)
    if not value > 0:  # also rejects nan
        raise argparse.ArgumentTypeError(f"expected a positive number of GB, got {text!r}")
    return value


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bif-reproduce",
        description="Reproduce the BIF rows of arXiv:2010.13872v2, section 5.",
    )
    p.add_argument("--list", action="store_true", help="list the cells and exit")
    p.add_argument(
        "--cells",
        default=None,
        help="comma list: all, table1, table2, mnist, a dataset or a cell id prefix "
        "(default: all; with only --report and/or --oracle nothing is run)",
    )
    p.add_argument("--seeds", type=int, default=5, help="seeds 0..N-1 (default 5)")
    p.add_argument("--threads-per-job", type=int, default=DEFAULT_THREADS)
    p.add_argument("--jobs", type=int, default=None, help="default: cpu_count // threads")
    p.add_argument("--mnist-jobs", type=int, default=2)
    p.add_argument(
        "--mem-budget",
        type=positive_gb,
        default=None,
        metavar="GB",
        help="estimated peak RAM of the groups running at once, GB = 2**30 bytes "
        f"(default: {DEFAULT_BUDGET_FRACTION * 100:.0f}%% of physical RAM)",
    )
    p.add_argument("--force", action="store_true", help="rerun runs already in the results")
    p.add_argument("--tune", action="store_true", help="grid-tune cells with status ROZNICA")
    p.add_argument(
        "--tune-val",
        action="store_true",
        help="tune inst-samp and inst-pe of Table 1 with the authors' 2020 grids (no KL) on a "
        "validation split of the training part, seeds 0 and 1; run the winner on the test set",
    )
    p.add_argument("--report", action="store_true", help="write the markdown report")
    p.add_argument(
        "--oracle",
        action="store_true",
        help="compute the exact upper bound of the global accuracy for Table 2 (about 45 s)",
    )
    p.add_argument("--results", type=Path, default=RESULTS_FILE)
    p.add_argument("--report-path", type=Path, default=REPORT_FILE)
    return p


def run_base(cells: list[Cell], seeds: list[int], a: argparse.Namespace, jobs: int) -> list[str]:
    specs = [RunSpec(c, base_hparams(c), s) for c in cells for s in seeds]
    return execute(
        specs, jobs, a.threads_per_job, a.mnist_jobs, a.results, a.force, mem_budget_gb=a.mem_budget
    )


def run_tune(cells: list[Cell], seeds: list[int], a: argparse.Namespace, jobs: int) -> list[str]:
    """Stage 1: the grid on seed 0 for ROZNICA cells; stage 2: the winner on all seeds."""
    ref_data = load_reference()
    records = read_records(a.results)
    targets = [c for c in cells if needs_tuning(ref_data, c, records, seeds, a.threads_per_job)]
    logger.info("cells to tune: %s", [c.cell_id for c in targets] or "none")
    if not targets:
        return []
    grid = [RunSpec(c, hp, 0, "grid") for c in targets for hp in grid_hparams(c)]
    errors = execute(
        grid, jobs, a.threads_per_job, a.mnist_jobs, a.results, a.force, mem_budget_gb=a.mem_budget
    )
    records = read_records(a.results)
    final: list[RunSpec] = []
    for c in targets:
        winner, reason = grid_winner(c, records, a.threads_per_job)
        if winner is None:
            if reason == "all_failed":
                logger.warning(
                    "%s: every grid configuration failed (NaN/inf), not tuned", c.cell_id
                )
            else:
                logger.warning("%s: no complete grid run, not tuned", c.cell_id)
            continue
        logger.info("%s: best grid configuration %s", c.cell_id, winner)
        final += [RunSpec(c, winner, s, "grid") for s in seeds]
    # --force applies to the grid only; the winner's seed-0 run is reused
    return errors + execute(
        final, jobs, a.threads_per_job, a.mnist_jobs, a.results, mem_budget_gb=a.mem_budget
    )


def run_tune_val(
    cells: list[Cell], seeds: list[int], a: argparse.Namespace, jobs: int
) -> list[str]:
    """Tuning of the local Table 1 cells without the test set.

    Stage 1: the variant's grid (`VAL_GRIDS`) on the validation split, seeds 0 and 1; stage 2:
    the winner (`val_winner`) on the test set, all `seeds`.
    """
    targets = [c for c in cells if val_tunable(c)]
    logger.info("cells to tune on validation: %s", [c.cell_id for c in targets] or "none")
    if not targets:
        return []
    grid = [
        RunSpec(c, hp, s, VAL_GRID_SOURCE)
        for c in targets
        for hp in val_grid_hparams(c)
        for s in VAL_SEEDS
    ]
    errors = execute(
        grid, jobs, a.threads_per_job, a.mnist_jobs, a.results, a.force, mem_budget_gb=a.mem_budget
    )
    records = read_records(a.results)
    final: list[RunSpec] = []
    for c in targets:
        winner, reason = val_winner(c, records, a.threads_per_job)
        if winner is None:
            if reason == "all_failed":
                logger.warning(
                    "%s: every validation configuration failed (NaN/inf), no val result", c.cell_id
                )
            else:
                logger.warning("%s: no complete validation grid, no val result", c.cell_id)
            continue
        logger.info("%s: best validation configuration %s", c.cell_id, winner)
        final += [RunSpec(c, winner, s, VAL_SOURCE) for s in seeds]
    # stage-2 runs differ from the grid by the split, so --force recomputes each run once
    return errors + execute(
        final, jobs, a.threads_per_job, a.mnist_jobs, a.results, a.force, mem_budget_gb=a.mem_budget
    )


def main() -> None:
    a = make_parser().parse_args()
    quiet_console()
    matrix = build_matrix()
    cells = select_cells(matrix, a.cells or "all")
    if not cells:
        sys.exit(f"no cells match {a.cells!r}")
    if a.list:
        for c in cells:
            ks = ",".join(map(str, c.ks)) or "-"
            logger.info("%-34s %-7s %-20s %-15s k=%s", c.cell_id, c.table, c.dataset, c.variant, ks)
        return

    seeds = list(range(a.seeds))
    jobs = a.jobs if a.jobs is not None else default_jobs(a.threads_per_job)
    run = a.cells is not None or a.tune or a.tune_val or not (a.report or a.oracle)
    errors: list[str] = []
    if run:
        errors += run_base(cells, seeds, a, jobs)
    if a.tune:
        errors += run_tune(cells, seeds, a, jobs)
    if a.tune_val:
        errors += run_tune_val(cells, seeds, a, jobs)
    if a.oracle:
        path = oracle_file(a.results)
        write_oracle(
            compute_oracle(ORACLE_DATASETS, ORACLE_KS, a.threads_per_job, git_commit()), path
        )
        logger.info("oracle bounds written to %s", path)
    if a.report:
        oracle = read_oracle(oracle_file(a.results))
        write_report(
            render(matrix, read_records(a.results), seeds, a.threads_per_job, oracle),
            a.report_path,
        )
        logger.info("report written to %s", a.report_path)
    if errors:
        logger.warning("%d runs failed:\n%s", len(errors), "\n".join(errors))
        sys.exit(1)


if __name__ == "__main__":
    main()
