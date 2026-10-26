import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from bif.paths import DATA_DIR, OUTPUTS_DIR

# Reference from commit 6b2dbb1 (before the refactor): xor with torch.manual_seed(0).
XOR_SEED0_MCC = 0.3476388888888889


def test_xor_seed0_mcc(tmp_path: Path) -> None:
    # tmp_path as cwd checks that nothing depends on the working directory
    out = subprocess.run(
        [sys.executable, "-m", "bif.run", "--dataset", "xor", "--seed", "0"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"mcc: (\S+)", out.stderr + out.stdout)
    assert m is not None
    mcc = float(m.group(1))
    assert mcc == XOR_SEED0_MCC


def test_seed_in_checkpoint_name_and_csv(tmp_path: Path) -> None:
    start = time.time()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bif.run",
            "--dataset",
            "xor",
            "--seed",
            "7",
            "--load_params",
            "0",
            "--epochs",
            "1",
            "--num_Dir_samples",
            "20",
            "--switch_nn",
            "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    fresh = [
        p
        for p in (OUTPUTS_DIR / "checkpoints_bif").glob("switches_xor_*_seed_7.pt")
        if p.stat().st_mtime >= start
    ]
    assert fresh
    last_row = (OUTPUTS_DIR / "results" / "grad_results_xor.csv").read_text().splitlines()[-1]
    assert last_row.split(",")[-1].strip() == "7"


def test_runs_num_loops_over_seeds(tmp_path: Path) -> None:
    out = subprocess.run(
        [sys.executable, "-m", "bif.run", "--dataset", "xor", "--runs_num", "2", "--seed", "0"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    text = out.stderr + out.stdout
    mccs = [float(m) for m in re.findall(r"INFO bif\.featimp: mcc: (\S+)", text)]
    assert len(mccs) == 2
    assert mccs[0] == XOR_SEED0_MCC
    assert re.search(r"mcc over 2 runs \(seeds 0\.\.1\)", text)
    ckpts = {p.name for p in (OUTPUTS_DIR / "checkpoints_bif").glob("switches_xor_*")}
    assert any(n.endswith("_seed_0.pt") for n in ckpts)
    assert any(n.endswith("_seed_1.pt") for n in ckpts)


@pytest.mark.parametrize("dataset", ["syn4", "syn6"])
def test_syn_local_switches_run(tmp_path: Path, dataset: str) -> None:
    # syn4 has a ragged per-sample ground truth (2 or 4 relevant features), syn6 a homogeneous one
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "bif.run",
            "--dataset",
            dataset,
            "--seed",
            "0",
            "--load_params",
            "0",
            "--epochs",
            "1",
            "--num_Dir_samples",
            "20",
            "--switch_nn",
            "1",
            "--batch",
            "500",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert re.search(r"mcc: (\S+)", out.stderr + out.stdout)


@pytest.mark.skipif(
    not (DATA_DIR / "MNIST" / "raw").exists(), reason="MNIST raw data not downloaded"
)
def test_bif_mnist_runs_on_cpu(tmp_path: Path) -> None:
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "bif.mnist.switch_mnist_featimp",
            "--seed",
            "0",
            "--classifier-epochs",
            "1",
            "--switch-epochs",
            "1",
            "--no-cuda",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert "accuracies:" in out.stderr + out.stdout
