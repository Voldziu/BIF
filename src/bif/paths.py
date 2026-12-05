from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
OUTPUTS_DIR = ROOT / "outputs"
EXPERIMENTS_DIR = ROOT / "experiments"
