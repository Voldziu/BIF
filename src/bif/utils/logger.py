import logging
from datetime import datetime

from bif.paths import OUTPUTS_DIR

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
ROOT_LOGGER_NAME = "bif"


def get_logger(name: str) -> logging.Logger:
    # modules run as scripts have __name__ == "__main__"; keep them inside the `bif` hierarchy
    if name != ROOT_LOGGER_NAME and not name.startswith(f"{ROOT_LOGGER_NAME}."):
        name = f"{ROOT_LOGGER_NAME}.{name}"
    return logging.getLogger(name)


def setup_logging(script_name: str) -> None:
    """Attach console (INFO) and file (DEBUG) handlers to the `bif` logger."""
    log_dir = OUTPUTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{script_name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"

    bif_logger = logging.getLogger(ROOT_LOGGER_NAME)
    for handler in list(bif_logger.handlers):
        bif_logger.removeHandler(handler)
        handler.close()
    bif_logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(LOG_FORMAT)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    bif_logger.addHandler(console)
    bif_logger.addHandler(file_handler)

    bif_logger.info("Logging to %s", log_path)
