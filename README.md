# BIF


## Installation

Requires Python >= 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root:

```
uv sync
```

This installs the `bif` package (editable) together with its dependencies and the
`bif`, `bif-train`, `bif-mnist` and `bif-mnist-posthoc` commands. Run them with `uv run <command>`
from any directory; all paths are resolved relative to the repository, not to the working directory.

## Repository layout

- `src/bif/` – the package (algorithm, models, data loaders, MNIST code).
- `data/` – data files only: `adult/`, `synthetic/`, `Kaggle_Credit/`, `sdgym/`, `MNIST/`,
  pre-trained models in `data/checkpoints/` and `data/rankings/global_ranks`.
- `outputs/` – everything the code produces (ignored by git): `checkpoints_bif/`, `rankings/`,
  `results/` and `logs/` (`logs/bif.log`, all runs appended; the console shows the `INFO` level).
- `experiments/` – benchmark methods (`experiments/comparison_methods/`) and trade-off experiments (`trade_offs/`).
- `tests/` – `uv run pytest` runs a smoke test (xor with `--seed 0` must give mcc 0.3476…; ~30 s).

### Development

```
uv run mypy                        # strict, enforced globally (src/bif and tests)
uv run ruff check
uv run pytest
uv run pre-commit run --all-files  # ruff + mypy hooks
```

mypy runs in strict mode with no exceptions besides `ignore_missing_imports` for libraries without
stubs, and `src/bif` ships a `py.typed` marker.

## Running the experiments

Common option: `--seed N` (`bif`, `bif-train`, `bif-mnist`) fixes the random seeds.
Without it `bif` and `bif-train` are not seeded and a single run varies between runs;
`bif-mnist` defaults to `--seed 5`.

`bif --runs_num N` (default 1) performs N runs in one process with seeds `s, s+1, …, s+N-1`,
where `s` is `--seed` (default 0 when `N > 1`), and logs a summary line
(`mcc over N runs (seeds s..s+N-1): mean ± std [values]`; `accuracy` for real-world datasets).
Switch checkpoints and rankings get a `_seed_N` suffix, so runs with different seeds never overwrite
each other, and every row of the results CSV ends with the seed (`-` when unseeded).
Synthetic data is generated with a fixed numpy seed and model g is the fixed checkpoint from
`data/checkpoints/`, so the run-to-run variation comes from torch (switch initialisation and training).

### I. Synthetic tabular datasets:

```
uv run bif --dataset xor
uv run bif --dataset xor --seed 0
```

Datasets: xor, subtract, orange_skin, nonlinear_additive, syn4, syn5, syn6, credit, adult_short, intrusion

The output is MCC (Mathews correlation coefficient).
Synthetic datasets are generated on the fly. Switch checkpoints, rankings and result tables are written to `outputs/`.

### II. Real-world tabular datasets

Please download the credit and intrusion dataset folders and place them in `data/`
(credit as `data/Kaggle_Credit/creditcard.csv`; intrusion files in `data/sdgym/`, which the code also tries to download there if missing):
https://www.dropbox.com/sh/ulzz7pca1wwgj6e/AACe5cNveQW_HH0TXGUb9Gnua?dl=0
https://www.dropbox.com/sh/kmox79wf4oc5nii/AADxJemXraWhFGm3kcl64Ckha?dl=0
The adult dataset is in the git repository (`data/adult/`).

```
uv run bif --dataset adult_short
```

Datasets: credit, adult_short, intrusion

The output is classification accuracy for k top features. To change the number of features selected specify, e.g. `--ktop 5`

The pre-trained models both for synthetic and real datasets are already in `data/checkpoints/`. One may train their own model by specifying `--train_model 1`, or with the stand-alone trainer:

```
uv run bif-train --dataset xor --mode train --train_epochs 500
```

The parameters stored in `src/bif/utils/params.yml` are applied by default (`--load_params 1`); use `--load_params 0` to override `--lr`, `--epochs`, `--batch`, e.g. a quick smoke test:

```
uv run bif --dataset adult_short --load_params 0 --epochs 1 --num_Dir_samples 20
```

### III. MNIST dataset

MNIST is downloaded to `data/MNIST/` on first use.

#### 1. Train posthoc accuracy model:

```
uv run bif-mnist-posthoc
```

The classifier is saved in `data/checkpoints/bin_mnist_classifiers/` (a pre-trained one for digits 3 vs 8 is included).

#### 2. Run BIF:

```
uv run bif-mnist
```

## Benchmark methods


### Table 1: Synthetic datasets (also used for fig 2.)
 
L2X: `experiments/comparison_methods/L2X/explain_invase_data.py` \
INVASE: `experiments/comparison_methods/INVASE/invase_synth_runs.sh` (calls `main_invase.py`)


### Table 3: MNIST data

L2X: `experiments/comparison_methods/L2X/l2x_mnist_patch_exp.py` \
INVASE: `experiments/comparison_methods/INVASE/invase_mnist_patch_exp.py` 

### Figure 3: Fairness trade-off

Classifier: `experiments/trade_offs/vfairness_weight_readout.py` \
INVASE: `experiments/comparison_methods/INVASE/invase_fair_adult.py`

### Figure 4: Privacy trade-off

Classifier: `experiments/trade_offs/featimp_vs_privacy.py` \
INVASE: `experiments/comparison_methods/INVASE/invase_private_adult.py`
