from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

Metric = Literal["mcc", "acc", "mnist"]
Status = Literal["ZGODNE", "LEPSZE", "ROZNICA", "BRAK", "NIEUDANE"]

# minimum tolerance per metric (fractions): 0.02 MCC, 1 pp tabular accuracy, 0.01 MNIST accuracy
MIN_TOLERANCE: dict[Metric, float] = {"mcc": 0.02, "acc": 0.01, "mnist": 0.01}

REFERENCE_FILE = Path(__file__).parent / "paper_reference.yml"


@dataclass(frozen=True)
class PaperValue:
    value: float
    sigma: float | None
    source: str


def tolerance(sigma: float | None, metric: Metric) -> float:
    """max(2 * paper sigma, minimum threshold); a missing sigma leaves only the threshold."""
    floor = MIN_TOLERANCE[metric]
    return floor if sigma is None else max(2 * sigma, floor)


def status(mean: float | None, ref: PaperValue, metric: Metric) -> Status:
    if mean is None:
        return "BRAK"
    tol = tolerance(ref.sigma, metric)
    if abs(mean - ref.value) <= tol:
        return "ZGODNE"
    return "LEPSZE" if mean > ref.value else "ROZNICA"


def load_reference(path: Path = REFERENCE_FILE) -> dict[str, Any]:
    with open(path) as f:
        data: dict[str, Any] = yaml.safe_load(f)
    return data


def _paper_value(entry: dict[str, Any]) -> PaperValue:
    sigma = entry.get("sigma")
    return PaperValue(
        value=float(entry["value"]),
        sigma=None if sigma is None else float(sigma),
        source=str(entry["source"]),
    )


def table1_ref(data: dict[str, Any], dataset: str, variant: str) -> PaperValue:
    return _paper_value(data["table1"][dataset][variant])


def table2_ref(data: dict[str, Any], dataset: str, mode: str, k: int) -> PaperValue:
    return _paper_value(data["table2"][dataset][mode][k])


def mnist_ref(data: dict[str, Any], k: int) -> PaperValue:
    return _paper_value(data["mnist"][k])
