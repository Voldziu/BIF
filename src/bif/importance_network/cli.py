"""`bif-importance-network`: the architecture experiment of the MNIST importance network.

Stage 1 tunes the learning rate of every candidate on the validation split, stage 2 runs the
chosen one on the test set, next to the untuned paper row; `--report` writes the report.
"""

import argparse
import sys
from pathlib import Path

from bif.importance_network import runner
from bif.importance_network.report import REPORT_FILE, write_report
from bif.importance_network.runner import RESULTS_FILE, STAGES, Training
from bif.importance_network.specs import TEST_SEEDS, VAL_SEEDS, Stage
from bif.mnist.importance_networks import CANDIDATES, cost
from bif.reproduce.runner import default_jobs
from bif.reproduce.store import read_records
from bif.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_THREADS = 2  # as bif-reproduce: the Tab. 4 values of the paper row hold at 2 threads


def parse_candidates(text: str) -> list[str]:
    """Comma list of candidate names or `all`; an unknown name lists the available ones."""
    names = [n.strip() for n in text.split(",") if n.strip()]
    if names == ["all"]:
        return list(CANDIDATES)
    for n in names:
        try:
            cost(n)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None
    if not names:
        raise argparse.ArgumentTypeError("no candidate given")
    return names


def parse_stages(text: str) -> list[Stage]:
    names = [n.strip() for n in text.split(",") if n.strip()]
    unknown = [n for n in names if n not in STAGES]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"stages are a comma list of {', '.join(STAGES)}")
    return [s for s in STAGES if s in names]


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return value


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bif-importance-network",
        description="Compare importance-network architectures on MNIST 3 vs 8: tune the "
        "learning rate on a validation split (seeds 0, 1), run the chosen one on the test set.",
    )
    p.add_argument("--list", action="store_true", help="list the candidates with cost and exit")
    p.add_argument(
        "--candidates",
        type=parse_candidates,
        default=None,
        help="comma list of candidate names or all (default: all; with only --report "
        "nothing is run)",
    )
    p.add_argument(
        "--seeds",
        type=positive_int,
        default=len(TEST_SEEDS),
        help=f"test seeds 0..N-1 of stage 2 and the paper row (default {len(TEST_SEEDS)}); "
        f"stage 1 always uses seeds {', '.join(map(str, VAL_SEEDS))}",
    )
    p.add_argument(
        "--stages",
        type=parse_stages,
        default=None,
        help=f"comma list of {', '.join(STAGES)} (default: all)",
    )
    p.add_argument("--threads-per-job", type=positive_int, default=DEFAULT_THREADS)
    p.add_argument("--jobs", type=int, default=None, help="default: cpu_count // threads")
    p.add_argument("--force", action="store_true", help="rerun runs already in the results")
    p.add_argument("--report", action="store_true", help="write the report from the results")
    p.add_argument("--results", type=Path, default=RESULTS_FILE)
    p.add_argument("--report-path", type=Path, default=REPORT_FILE)
    p.add_argument(
        "--classifier-epochs",
        type=positive_int,
        default=Training.classifier_epochs,
        help="epochs of g; smoke runs only, needs --results other than the default",
    )
    p.add_argument(
        "--switch-epochs",
        type=positive_int,
        default=Training.switch_epochs,
        help="epochs of the importance network; smoke runs only, as --classifier-epochs",
    )
    return p


def _int(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def list_candidates() -> None:
    logger.info("%-15s %10s %20s", "candidate", "parameters", "multiply-adds")
    for name in CANDIDATES:
        c = cost(name)
        logger.info("%-15s %10s %20s", name, _int(c.params), _int(c.mult_adds))


def main(argv: list[str] | None = None) -> None:
    p = make_parser()
    a = p.parse_args(argv)
    with runner.quiet_console():
        _main(p, a)


def _main(p: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    if a.list:
        list_candidates()
        return
    training = Training(a.classifier_epochs, a.switch_epochs)
    if training != Training() and a.results.resolve() == RESULTS_FILE.resolve():
        # the run key does not hold the epochs, so short runs would pass for real ones
        p.error("--classifier-epochs/--switch-epochs need a --results file of their own")

    run = a.candidates is not None or a.stages is not None or not a.report
    errors: list[str] = []
    if run:
        errors = runner.run_experiment(
            a.candidates or list(CANDIDATES),
            test_seeds=list(range(a.seeds)),
            stages=a.stages or list(STAGES),
            jobs=a.jobs if a.jobs is not None else default_jobs(a.threads_per_job),
            threads=a.threads_per_job,
            results=a.results,
            force=a.force,
            training=training,
        )
    if a.report:
        write_report(read_records(a.results), a.report_path)
        logger.info("report written to %s", a.report_path)
    if errors:
        logger.warning("%d runs failed:\n%s", len(errors), "\n".join(errors))
        sys.exit(1)


if __name__ == "__main__":
    main()
