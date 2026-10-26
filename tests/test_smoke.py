import re
import subprocess
import sys
from pathlib import Path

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
