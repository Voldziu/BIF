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
- `tests/` – `uv run pytest` runs the tests, incl. a smoke test (xor with `--seed 0` must equal the per-machine reference in `tests/reference_values.json`).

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

If Dropbox is not reachable, the credit dataset is also on OpenML (dataset 1597, the same 284807
transactions). Download `dataset_1597.pq` from https://data.openml.org/datasets/0000/1597/dataset_1597.pq
and convert it once (OpenML stores `Class` as text, the loader expects integers):

```
mkdir -p data/Kaggle_Credit
uv run --with pyarrow python -c "import pandas as pd; df = pd.read_parquet('dataset_1597.pq'); df['Class'] = df['Class'].astype(int); df.to_csv('data/Kaggle_Credit/creditcard.csv', index=False)"
```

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

`--importance-network NAME` swaps the importance network for one of the candidates of the
architecture experiment (`mlp-paper`, `mlp-300`, `mlp-100`, `mlp-30`, `mlp-10`, `mlp-3`,
`cnn-wide`, `cnn-wide-half`, `cnn-neigh`, `cnn-neigh-half`, `cnn-local`, `cnn-local-half`,
`global`; see `src/bif/mnist/importance_networks.py`). The default, `mlp-paper`, is the paper's
network, and a run without the option gives the same results as before. An unknown name stops
the run with the list of names before any data is loaded or any model trained. With any other
network the evaluation keeps exactly k patches even when patch scores tie (the lower patch index
wins); the default path keeps the paper's selection, which stops on a tie.

```
uv run bif-mnist --switch-epochs 1 --classifier-epochs 1 --importance-network cnn-wide
```

### IV. Reproducing the paper results (BIF rows of section 5)

`bif-reproduce` runs every BIF cell of Tables 1, 2 and 4 of the paper (Syn1-6 global / inst-samp /
inst-pe; adult and credit local and global for k = 1, 3, 5; MNIST 3 vs 8 for k = 1..5) on seeds
0..4, compares the means with the paper and writes `docs/reproduction/bif-paper-results.md`. Conclusions from the reproduction (in Polish, written by hand) are in
`docs/reproduction/wnioski.md`.
Intrusion, Diabetes and the benchmark methods are not included.

```
uv run bif-reproduce --list                        # the cells, no computation
caffeinate -i uv run bif-reproduce --cells all     # all cells (macOS: keep the machine awake)
caffeinate -i uv run bif-reproduce --cells all --mem-budget 12   # the same with at most 12 GB of estimated RAM
uv run bif-reproduce --cells table1 --seeds 5      # a subset: table1, table2, mnist, a dataset or cell id
caffeinate -i uv run bif-reproduce --tune          # grid-tune the cells with status ROZNICA or NIEUDANE
uv run bif-reproduce --tune-val --cells t1/xor     # tune xor inst-samp and inst-pe on a validation split
uv run bif-reproduce --report                      # only (re)write the report
uv run bif-reproduce --oracle --report             # upper bound of the global accuracy (Table 2), then the report
```

- Results are appended to `outputs/reproduction/results.jsonl`; an interrupted series resumes
  where it stopped (`--force` recomputes).
- Runs execute in parallel on the CPU: `--jobs N` processes (default `cpu_count // threads`),
  each with `--threads-per-job` torch threads (default 2). The thread count changes floating-point
  results, so it is fixed for the whole series and stored with every record; with the same thread
  count `--jobs 1` and `--jobs N` give identical values. The GPU is not used: the models are small
  and GPU results would not match the CPU reference bit for bit.
- Memory limits the parallelism, not the cores. With Dirichlet sampling a run pushes
  `batch × num_Dir_samples` rows through model g in every training step, so one process needs
  up to 5 GB (Syn3 inst-samp; adult local-params 3.3 GB); point-estimate runs and MNIST need
  about 0.5 GB. The test of the switches computes only the importance network: the paper's code
  also ran model g over all `n_test × num_Dir_samples` rows with autograd on and discarded the
  output, which took up to 13 GB (adult) with identical results.
  - `bif-reproduce` estimates the peak RAM of every group of runs from its hyperparameters
    (`src/bif/reproduce/memory.py`, calibrated on an M5 Pro with a 20% margin). A group starts only
    when the estimates of the running groups fit into `--mem-budget GB` (default: 70% of the
    physical RAM, GB = 2^30 bytes). `--jobs` stays the upper limit on processes.
  - A group estimated above the budget runs alone, with a warning.
  - Groups start from the most expensive one, each in a fresh process. Every record stores the
    wall time of its group (`group_seconds`) and the peak RSS of the group's process
    (`group_max_rss_mb`, `null` with `--jobs 1`). The log warns when a group used more than
    estimated.
- On 24 GB of RAM keep the defaults (`--jobs 9`, budget 16.8 GB). If other applications hold a
  lot of memory, lower the budget, e.g. `--mem-budget 12`. More processes do not make a series
  faster once memory runs out: the system compresses and swaps memory, `kernel_task` takes the
  CPU, and the processes wait. Before the budget existed, `--jobs 9` on 24 GB ended in 11 GB of
  swap with 65% of the cores idle.
- Variants missing from `params.yml` use the dataset's base hyperparameters with only
  `switch_nn` / `point_estimate` / `kl_term` changed; inst-pe is always run without KL
  (`kl_term=0`, Appendix B.1). `--tune` searches lr x alpha x epochs
  (18 configurations) on seed 0 for cells that disagree with the paper and reruns the best one on
  all seeds; it selects on the test set, so tuned results are optimistic and marked as such.
- `--tune-val` tunes the 12 local cells of Table 1 (inst-samp and inst-pe of Syn1-6; other
  selected cells are left out) without looking at the test set.
  - Each variant searches its own grid, taken from the authors' runs of 2020, and both run
    without KL (`kl_term=0`; alpha stays at its `params.yml` value and has no effect without KL):
    inst-samp lr {0.1, 0.01} x epochs {5, 10, 20, 50} x num_Dir_samples {20, 50, 100} at batch 110
    (24 configurations), inst-pe lr {0.01, 0.05, 0.1} x epochs {3, 5, 10, 20, 50} x
    batch {10, 50, 110, 200} (60 configurations).
  - Every configuration is trained on the first 80% of the training part and scored on the
    remaining 20% (a validation split carved from the training part), with seeds 0 and 1. These
    records have `hp_source` `val-grid` and do not appear in the tables.
  - The configuration with the best mean MCC over the two seeds wins; one that failed (NaN/inf
    switches) on either seed loses, and ties go to the earlier configuration. The winner is
    trained on the whole training part and evaluated on the test set for every seed (`--seeds`),
    stored as `hp_source` `val`, and shown in Table 1 as "na walidacji" next to the base and
    `--tune` rows, with its configuration and its own status. A cell whose grid is incomplete or
    failed entirely gets no `val` result, with a warning.
  - As with `--tune`, the base series runs first; `--force` recomputes both stages. All 12 cells
    (about 1000 validation runs and 60 final ones) take roughly an hour on an M5 Pro.
- Status per cell: tolerance = max(2 * paper sigma, 0.02 MCC / 0.01 accuracy); ZGODNE (within),
  LEPSZE (above), ROZNICA (below), BRAK (incomplete series), NIEUDANE (a seed produced NaN/inf
  importance switches; such a run is stored without a value, not retried without `--force`, and
  `bif` exits with an error for it instead of reporting a metric).
- `--oracle` computes, for adult and credit and k = 1, 3, 5, the best accuracy any set of k
  features can reach under the evaluation protocol of `bif` (features outside the set replaced
  by their test-set mean, model g in train mode), by trying every set (about 45 s). It is written
  to `outputs/reproduction/oracle.json` and shown in the report below Table 2; it is
  informative and does not change any status. Where the paper is above the bound (global k = 1),
  no feature ranking can reproduce the paper's value under this protocol.
- A full base run (110 runs in 45 groups) takes 13 min on an Apple M5 Pro (18 cores, 24 GB) with
  the defaults (`--jobs 9`, budget 16.8 GB, 2 threads per job), with up to 7 groups at once and
  0.9 GB written to swap in two short bursts. Before the memory budget and the lighter test of
  the switches it took 75 min, and 9 processes on 24 GB ended in 11 GB of swap. Every `nonlinear_additive` run
  rewrites the tracked `data/synthetic/nonlinear_additive/` file; restore it afterwards with
  `git checkout -- data/synthetic/nonlinear_additive/`.
- MNIST is downloaded on first use. Behind a TLS-inspecting proxy Python may reject the
  certificate; point `SSL_CERT_FILE` to a CA bundle that includes the proxy's CA.

Exact values depend on the machine and the torch thread count. The smoke test compares xor with
`--seed 0` against a per-machine reference in `tests/reference_values.json`; on a new machine it is
skipped until recorded with `BIF_RECORD_REFERENCE=1 uv run pytest tests/test_smoke.py::test_xor_seed0_mcc`
(only on code known not to change results).

### V. Architecture of the MNIST importance network

`bif-importance-network` compares 13 importance networks for MNIST 3 vs 8 (the candidates of
`--importance-network` above) on quality and cost. Everything else stays as in the default
`bif-mnist`: the task, the 4x4 patches, the post-hoc classifier, epochs and batch size. For a
given seed and data split every candidate starts from a copy of the same trained model g.

```
uv run bif-importance-network --list                          # candidates with cost, no training
caffeinate -i uv run bif-importance-network                   # both stages and the paper row
uv run bif-importance-network --candidates mlp-3,global       # a subset of the candidates
uv run bif-importance-network --report                        # only (re)write the report
uv run bif-importance-network --candidates mlp-3 --seeds 1 --stages val,test \
    --classifier-epochs 1 --switch-epochs 1 --results /tmp/smoke.jsonl   # a smoke run, seconds
```

- Stage 1 picks the learning rate of every candidate from 1e-3, 3e-3 and 1e-2: model g and
  the importance network train on 80% of the training part, post-hoc accuracy is measured on the
  remaining 20%, seeds 0 and 1. The best mean over both seeds and k = 1..5 wins; a tie goes to the
  smaller rate.
- Stage 2 runs the chosen rate on the full training part and the test set, seeds 0..N-1
  (`--seeds`, default 5). A candidate whose grid is incomplete (a run missing or failed) gets no
  stage 2, with a warning. Next to it runs the paper row: `mlp-paper` at lr 0.003 through the
  unchanged `bif-mnist` path, whose values equal the Tab. 4 cell of `bif-reproduce` at the same
  thread count. `--stages val,test,paper` limits what runs.
- Evaluation keeps the k patches with the highest scores; where scores tie, the lower patch
  index wins (small convolutions often score patches alike, and the paper's selection would
  stop the run). Without a tie these are the patches the paper's selection keeps. The label leak
  uses the same patches.
- Cost is analytic: trainable parameters and multiply-adds per explanation (one image through
  the importance network). Training time of the importance network is stored as a secondary
  measure.
- Results are appended to `outputs/importance-network/results.jsonl`, one record per
  (candidate, lr, stage, seed, k) with accuracy, cost, training time, per-epoch loss, label leak
  of the selected patches, thread count, environment and timestamp. Every run is appended as
  soon as it ends, also with `--jobs` above 1, so an interrupted series loses only the runs in
  progress. A rerun skips runs already in the file (`--force` recomputes). `--results PATH` uses another file; `--classifier-epochs`
  and `--switch-epochs` shorten training for smoke runs and need such a file of their own.
- Runs sharing (stage, seed) form one group that trains g once, so stage 1 runs at most 2 groups
  at once and stage 2 up to 5 plus the paper row. `--jobs` and `--threads-per-job` (default 2)
  work as in `bif-reproduce`.
- `--report` writes `docs/importance-network/mnist-architecture.md` (and a figure next to it) from
  the results file: candidates sorted by multiply-adds, the chosen rate, accuracy ± std for
  k = 1..5, status against the tuned `mlp-paper`, label leak, training time, the paper row and
  the winner (the cheapest candidate meeting the criterion).

#### Robust evaluation (`--robust`)

Post-hoc accuracy rewards an importance network that encodes the class in *where* its patches
lie (`docs/importance-network/leak-check/wynik.md`). `--robust` scores the same stage-2 networks
again (same g, seed and chosen learning rate, test set, seeds 0..N-1) with two measures that
such a label leak cannot raise:

```
caffeinate -i uv run bif-importance-network --robust          # all candidates, seeds 0..4
uv run bif-importance-network --robust --report               # only (re)write the robust report
uv run bif-importance-network --robust --candidates global --seeds 1 --classifier-epochs 1 \
    --switch-epochs 1 --evaluator-epochs 1 --robust-results /tmp/robust-smoke.jsonl  # smoke run
```

- **Content sufficiency**: accuracy against the true label of an evaluator classifier that sees
  the kept pixels and the 49-bit patch mask. It is trained on the training part with masks of
  1..5 patches drawn independently of the image (30 epochs; seeds 0 and 1, stored as
  `outputs/importance-network/evaluator_seed{0,1}.pt`, retrained with `--force`). Seed 0 gives
  the results, seed 1 only their stability.
- **Faithfulness to g**: the k selected patches are zeroed and the change of g's answer is
  measured against its answer on the full image: the share of images whose class changes and
  the mean drop of the probability of g's class.
- Baselines (`random`: k uniform patches; `random-ink`: k patches with ink) and diagnostics
  (`label-coder`: a choice that depends on the class only; the class from the mask alone; the
  evaluator with the patches of an opposite-class image) are stored next to the candidates.
- The learning rates are read from `--results` (stage 1), which is never written; a candidate
  without a stage-1 grid is an error and is not trained. Records go to
  `outputs/importance-network/robust.jsonl` (`--robust-results`), one per (name, seed, k), with
  the post-hoc accuracy computed again. In the environment of the stage-2 records it must equal
  them bit for bit, and a difference is reported as an error; elsewhere a warning replaces the
  comparison. Resume and `--force` work as above; the run is one process (no `--jobs`/`--stages`).
- `--robust --report` writes `docs/importance-network/mnist-robust-eval.md`: both measures with
  their baselines and the robust criterion (max(2·σ, 0.01) against `mlp-paper`, per measure),
  the robust winner (cheapest candidate meeting both), the post-hoc accuracy for comparison,
  the diagnostics and the stability of the evaluator.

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
