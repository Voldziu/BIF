import platform
import subprocess
from pathlib import Path

import torch


def cpu_name() -> str:
    """Processor model: sysctl on macOS, /proc/cpuinfo on Linux, platform.processor() otherwise."""
    system = platform.system()
    if system == "Darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            )
            if out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    elif system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def env_fingerprint(threads: int | None = None) -> str:
    """Environment key for exact numeric results: system, arch, CPU, torch version, torch threads.

    Float reductions depend on all of these, so exact reference values are only comparable
    within one fingerprint. `threads` defaults to the current `torch.get_num_threads()`.
    """
    n_threads = torch.get_num_threads() if threads is None else threads
    return (
        f"{platform.system()}-{platform.machine()}-{cpu_name()}"
        f"-torch{torch.__version__}-threads{n_threads}"
    )
