import logging

from bif.paths import OUTPUTS_DIR

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
LOG_FILE = OUTPUTS_DIR / "logs" / "bif.log"
ROOT_LOGGER_NAME = "bif"


def _configure() -> None:
    root = logging.getLogger(ROOT_LOGGER_NAME)
    if root.handlers:
        return
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    file_handler = logging.FileHandler(LOG_FILE)  # appends; ponytail: rotate if the file grows
    file_handler.setLevel(logging.DEBUG)
    for handler in (console, file_handler):
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    _configure()
    # modules run as scripts have __name__ == "__main__"; keep them inside the `bif` hierarchy
    if name != ROOT_LOGGER_NAME and not name.startswith(f"{ROOT_LOGGER_NAME}."):
        name = f"{ROOT_LOGGER_NAME}.{name}"
    return logging.getLogger(name)
