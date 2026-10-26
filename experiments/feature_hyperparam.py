import argparse
import subprocess
import sys

from sklearn.model_selection import ParameterGrid

from bif.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="adult_short")
    parser.add_argument("--ktop_real", default=1, type=int)
    args = parser.parse_args()

    params = ParameterGrid(
        {
            "dataset": [args.dataset],
            "lr": [0.005, 0.1, 0.05, 0.01],
            "epochs": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20],
            "batch": [10, 50, 110, 200],
            "ktop_real": [args.ktop_real],
        },
    )

    for p in params:
        logger.info("%s", p)
        # --load_params 0, otherwise params.yml overrides lr/epochs/batch from the grid
        cmd = [sys.executable, "-m", "bif.run", "--load_params", "0"]
        for key, value in p.items():
            cmd += [f"--{key}", str(value)]
        subprocess.call(cmd)


if __name__ == "__main__":
    main()
