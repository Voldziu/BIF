import json
import os
import urllib.request
from collections.abc import Callable
from typing import Any

import numpy as np

from bif.paths import DATA_DIR

BASE_URL = "http://sdgym.s3.amazonaws.com/datasets/"
DATA_PATH = DATA_DIR / "sdgym"


def _load_json(path: str) -> Any:
    with open(path) as json_file:
        return json.load(json_file)


def _load_file(filename: str, loader: Callable[[str], Any]) -> Any:
    local_path = os.path.join(DATA_PATH, filename)
    if not os.path.exists(local_path):
        os.makedirs(DATA_PATH, exist_ok=True)
        urllib.request.urlretrieve(BASE_URL + filename, local_path)

    return loader(local_path)


def _get_columns(metadata: dict[str, Any]) -> tuple[list[int], list[int]]:
    categorical_columns: list[int] = []
    ordinal_columns: list[int] = []
    for column_idx, column in enumerate(metadata["columns"]):
        if column["type"] == "categorical":
            categorical_columns.append(column_idx)
        elif column["type"] == "ordinal":
            ordinal_columns.append(column_idx)

    return categorical_columns, ordinal_columns


def load_dataset(name: str, benchmark: bool = False) -> tuple[Any, ...]:
    data = _load_file(name + ".npz", np.load)
    meta = _load_file(name + ".json", _load_json)

    categorical_columns, ordinal_columns = _get_columns(meta)

    train = data["train"]
    if benchmark:
        return train, data["test"], meta, categorical_columns, ordinal_columns

    return train, categorical_columns, ordinal_columns


if __name__ == "__main__":
    load_dataset("adult")
