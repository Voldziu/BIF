import numpy as np

from bif.paths import EXPERIMENTS_DIR
from bif.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


def main():
    setup_logging("local_to_global")
    path_lime = (
        EXPERIMENTS_DIR / "comparison_methods" / "LIME" / "ranks" / "orange_skin_local_ranks.npy"
    )
    ran = np.load(path_lime)
    ran = np.array(ran)
    logger.debug("ran: %s", ran)
    logger.debug("ran[0]: %s", ran[0])

    ll = np.argsort(ran)
    logger.debug("ll: %s", ll)
    logger.info("num points: %s", len(ll))

    # sum argsort and those will be the points

    points = np.sum(ll, axis=0)

    allpoints_argsort = np.argsort(points)
    str_allpoints = ",".join([str(a) for a in allpoints_argsort])
    logger.info("%s", str_allpoints)


if __name__ == "__main__":
    main()
