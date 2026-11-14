"""Per-machine reference values: exact float results depend on CPU, torch and thread count."""

import json
import os
from pathlib import Path

import pytest

from bif.utils.env import env_fingerprint

REFERENCE_FILE = Path(__file__).parent / "reference_values.json"
RECORD_ENV_VAR = "BIF_RECORD_REFERENCE"


def lookup(name: str, fingerprint: str, path: Path = REFERENCE_FILE) -> float | None:
    data = json.loads(path.read_text())
    entry = data.get(name, {}).get(fingerprint)
    return None if entry is None else float(entry["value"])


def record(name: str, fingerprint: str, value: float, path: Path = REFERENCE_FILE) -> None:
    """Add a new entry; an existing one is never overwritten."""
    data = json.loads(path.read_text())
    entries = data.setdefault(name, {})
    if fingerprint in entries:
        raise ValueError(f"reference {name!r} for {fingerprint!r} already exists")
    entries[fingerprint] = {"value": value, "note": "recorded with " + RECORD_ENV_VAR}
    path.write_text(json.dumps(data, indent=2) + "\n")


def check_reference(name: str, value: float, threads: int | None = None) -> None:
    """Assert `value` equals the reference for this machine; skip (or record) when unknown."""
    fingerprint = env_fingerprint(threads)
    expected = lookup(name, fingerprint)
    if expected is None:
        if os.environ.get(RECORD_ENV_VAR) == "1":
            record(name, fingerprint, value)
            return
        pytest.skip(
            f"no {name} reference for {fingerprint!r}; on code known not to change results run "
            f"{RECORD_ENV_VAR}=1 uv run pytest tests/test_smoke.py::test_xor_seed0_mcc"
        )
    assert value == expected
