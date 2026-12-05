import random

import numpy as np
import torch

from bif.utils.logger import get_logger

logger = get_logger(__name__)


def set_seed(seed: int | None) -> None:
    """Seed `random`, numpy and torch; `None` leaves all generators untouched."""
    if seed is None:
        logger.info("No seed set")
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    logger.info("Seed set to %d", seed)
