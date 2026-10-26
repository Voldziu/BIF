# BIF typing (mypy strict) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `uv run mypy` (strict) is clean on `src/bif` and `tests/`, enforced by a pre-commit hook.

**Architecture:** `strict = true` is global from Task 1. Modules not yet typed are listed in one temporary `[[tool.mypy.overrides]]` block with the strict rules relaxed; each task types some modules and deletes them from that list. The last task deletes the block. Tasks go callee-first (a typed module must not call an untyped one, which `disallow_untyped_calls` would reject).

**Tech Stack:** Python 3.12, mypy >=2.4, uv, pre-commit, pytest, ruff.

Spec: `docs/superpowers/specs/2026-10-26-bif-typing-design.md` (read it; Polish).

## Global Constraints

- Annotations only. Algorithm, hyperparameters and RNG consumption order unchanged. No logic edits, no renames, no reordering of statements, no new `cast(...)` unless a `# type: ignore` cannot express it.
- `# type: ignore[code]` only with the error code and a one-sentence reason in the comment. `warn_unused_ignores` is on.
- If typing reveals a real bug in paper code, do NOT fix it: add a bullet to `REFACTOR_PROBLEMS.md` (Polish, file/line + what is wrong) and silence the error minimally (`# type: ignore[code]  # see REFACTOR_PROBLEMS.md`).
- Types: `argparse.Namespace` for `args`; `torch.Tensor` / `np.ndarray` without shape or dtype; Python 3.12 syntax (`X | None`, `list[int]`, `dict[str, float]`). Do not convert `args` to a dataclass.
- Libraries without stubs (`sklearn`, `torchvision`): `ignore_missing_imports` per module in overrides, never global.
- Scope: `src/bif` and `tests/`. `experiments/` is excluded and must not be touched.
- Every commit message ends with the trailer line `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`. Do not commit `.superpowers/`, `outputs/`, `data/` generated files.
- Pre-existing uncommitted change: `src/bif/train_network.py` has trailing-comma formatting edits made by the user's editor. Task 4 touches that file; keep those edits (do not revert them) and include them in Task 4's commit.

## Verification block (referred to as "VERIFY" in tasks)

Run from the repo root after each task, all must pass:

```bash
uv run mypy                                   # "Success: no issues found"
uv run ruff check src/bif tests
uv run ruff format --check src/bif tests
uv run pytest -q                              # smoke test: xor --seed 0 -> mcc 0.3476388888888889 (~30 s)
uv run python .superpowers/sdd/ast_check.py BASE_SHA <changed src/bif files>   # every file "OK", exit 0
```

`BASE_SHA` = the commit before the task. The AST script strips annotations, imports and `cast` wrappers from old and new versions and requires identical code; it also fails if an import was lost. Also import every `bif.*` module from an empty temp dir and confirm nothing besides the `outputs/logs` side effect appears in that dir:

```bash
cd "$(mktemp -d)" && uv run --project <repo> python -c "import pkgutil, importlib, bif; [importlib.import_module(m.name) for m in pkgutil.walk_packages(bif.__path__, 'bif.')]; import os; print(os.listdir('.'))"   # prints []
```

## File Structure

- Modify: `pyproject.toml` (mypy config, overrides, dev deps), `.pre-commit-config.yaml` (mypy hook), `tests/test_smoke.py` (annotation), every module in `src/bif/**` (annotations), `REFACTOR_PROBLEMS.md` (mypy note, real bugs found).
- Create: `src/bif/py.typed` (empty).
- Strict errors today (`mypy --strict src/bif`): mnist_utils 51, featimp 41, switch_model_wrapper 31, mnist_posthoc_accuracy_eval 27, train_network 26, make_synthetic_datasets 25, switch_mnist_featimp 22, run 17, evaluation_metrics 16, tab_dataloader 14, switch_MLP 8, sdgym_like 8, synthetic_data_loader 5, nn_3hidden 4, local_to_global 2. Already clean: `paths`, `utils/logger`, `utils/seed`, all `__init__`.

---

### Task 1: mypy configuration, stubs, hook (green baseline)

**Files:**
- Modify: `pyproject.toml`, `.pre-commit-config.yaml`, `tests/test_smoke.py`
- Create: `src/bif/py.typed`

**Interfaces:**
- Produces: `[[tool.mypy.overrides]]` block named by the comment `# TEMPORARY: remove modules from this list as they get typed` listing exactly these 15 modules (tasks delete entries from `module = [...]`):
  `bif.evaluation_metrics`, `bif.models.nn_3hidden`, `bif.models.switch_MLP`, `bif.local_to_global`, `bif.data.sdgym_like`, `bif.data.tab_dataloader`, `bif.data.synthetic_data_loader`, `bif.data.make_synthetic_datasets`, `bif.train_network`, `bif.featimp`, `bif.run`, `bif.mnist.mnist_utils`, `bif.mnist.switch_model_wrapper`, `bif.mnist.mnist_posthoc_accuracy_eval`, `bif.mnist.switch_mnist_featimp`.

- [ ] **Step 1: Install stubs**

```bash
uv add --dev types-PyYAML pandas-stubs
```

- [ ] **Step 2: Add mypy config to `pyproject.toml`** (append after the ruff sections)

```toml
[tool.mypy]
python_version = "3.12"
files = ["src/bif", "tests"]
exclude = ["experiments"]
strict = true

[[tool.mypy.overrides]]
module = ["sklearn.*", "torchvision.*"]
ignore_missing_imports = true

# TEMPORARY: remove modules from this list as they get typed
[[tool.mypy.overrides]]
module = [
    "bif.evaluation_metrics",
    "bif.models.nn_3hidden",
    "bif.models.switch_MLP",
    "bif.local_to_global",
    "bif.data.sdgym_like",
    "bif.data.tab_dataloader",
    "bif.data.synthetic_data_loader",
    "bif.data.make_synthetic_datasets",
    "bif.train_network",
    "bif.featimp",
    "bif.run",
    "bif.mnist.mnist_utils",
    "bif.mnist.switch_model_wrapper",
    "bif.mnist.mnist_posthoc_accuracy_eval",
    "bif.mnist.switch_mnist_featimp",
]
disallow_untyped_defs = false
disallow_incomplete_defs = false
disallow_untyped_calls = false
disallow_untyped_decorators = false
disallow_any_generics = false
disallow_subclassing_any = false
check_untyped_defs = false
warn_return_any = false
```

- [ ] **Step 3: Run mypy and make it green**

Run: `uv run mypy`
Expected: either `Success: no issues found` or a short list. Fix by (a) adding to the relaxed override block the flags that still fire (if any other flag fires, add `<flag> = false` to the TEMPORARY block with the same comment; do not add flags that are not needed), (b) if a stub is still reported missing for a library other than `sklearn`/`torchvision`, add it to the `ignore_missing_imports` module list. Do not edit source modules except `tests/test_smoke.py`.

- [ ] **Step 4: Type the test**

In `tests/test_smoke.py` change the signature to `def test_xor_seed0_mcc(tmp_path: Path) -> None:` and add `from pathlib import Path` (sorted imports; `uv run ruff check --fix tests` if needed). The regex match result must stay as is; if mypy complains about `.group(1)` on `Match | None`, add `assert m is not None` after `m = re.search(...)` (split the line) rather than ignoring.

- [ ] **Step 5: Add `py.typed` and the pre-commit hook**

Create the empty file `src/bif/py.typed`. Replace the mypy hook in `.pre-commit-config.yaml` with:

```yaml
      - id: mypy
        name: mypy
        entry: uv run mypy
        language: system
        types: [python]
        pass_filenames: false
```

(`pass_filenames: false` makes mypy use `files`/`exclude` from `pyproject.toml`; with explicit filenames pre-commit would bypass `exclude`.)

- [ ] **Step 6: VERIFY**

Run the VERIFY block (AST check only on `tests` is not needed; no `src/bif` source file changed). Then `uv run pre-commit run --all-files`: all three hooks must pass and the tree must stay clean afterwards (`git status --short`). Confirm `src/bif/py.typed` is included by the build: `uv build --wheel -o "$(mktemp -d)"` and `unzip -l` on the wheel lists `bif/py.typed` (if `uv build` needs network, report instead of failing).

- [ ] **Step 7: Update `REFACTOR_PROBLEMS.md`**

In the section `## Narzędzia (odłożone)` replace the whole `mypy strict` bullet with: `- **mypy strict**: wprowadzany stopniowo wg `docs/superpowers/specs/2026-10-26-bif-typing-design.md`; hook mypy w pre-commit działa i przechodzi (konfiguracja w `pyproject.toml`, tymczasowa lista wyjątków w `[[tool.mypy.overrides]]` kurczy się z każdym krokiem).` Keep the `--force-exclude` bullet.

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml uv.lock .pre-commit-config.yaml tests/test_smoke.py src/bif/py.typed REFACTOR_PROBLEMS.md
git commit -m "build: add mypy strict config, stubs and pre-commit hook

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

### Task 2: evaluation_metrics, models, local_to_global

**Files:**
- Modify: `src/bif/evaluation_metrics.py`, `src/bif/models/nn_3hidden.py`, `src/bif/models/switch_MLP.py`, `src/bif/local_to_global.py`, `pyproject.toml`

**Interfaces:**
- Consumes: Task 1 override block.
- Produces: fully typed `bif.evaluation_metrics` (`binary_classification_metrics`, `compute_median_rank` used by `featimp`), `bif.models.nn_3hidden` (`FC`, `FC_net`), `bif.models.switch_MLP` (`Model_switchlearning`, `Modelnn`). Public signatures keep their parameter names and order.

- [ ] **Step 1: Remove the four modules from the TEMPORARY override list** (`bif.evaluation_metrics`, `bif.models.nn_3hidden`, `bif.models.switch_MLP`, `bif.local_to_global`) in `pyproject.toml`.

- [ ] **Step 2: Run `uv run mypy`; expect ~30 errors in those 4 files** (no-untyped-def, generics, arg-type).

- [ ] **Step 3: Add annotations until `uv run mypy` is clean.** Read each function body to choose types; `torch.nn.Module.forward` returns `torch.Tensor`; `__init__` returns `-> None`. Keep default values as they are. For numeric results whose type depends on inputs use the narrowest honest type (`float`, `np.ndarray`, `torch.Tensor`); use `Any` (from `typing`) only where a value genuinely has no useful type, and prefer that to `# type: ignore`.

- [ ] **Step 4: VERIFY** with `BASE_SHA` = the commit before this task and the four files as the AST-check list.

- [ ] **Step 5: Commit**

```bash
git add src/bif pyproject.toml REFACTOR_PROBLEMS.md
git commit -m "types: type evaluation_metrics, models and local_to_global

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

### Task 3: data package

**Files:**
- Modify: `src/bif/data/sdgym_like.py`, `src/bif/data/tab_dataloader.py`, `src/bif/data/synthetic_data_loader.py`, `src/bif/data/make_synthetic_datasets.py`, `pyproject.toml`

**Interfaces:**
- Consumes: Task 1 override block.
- Produces: typed loaders used by `train_network`: `load_adult_short`, `load_credit`, `load_intrusion` (tab_dataloader), `synthetic_data_loader`, `generate_data`, `generate_invase`. Return types of the loaders are tuples of `np.ndarray` (and a datatypes entry that may be `np.ndarray | None`; read the code to confirm and use exactly what it returns).

- [ ] **Step 1: Remove the four `bif.data.*` modules from the TEMPORARY list.**

- [ ] **Step 2: Run `uv run mypy`; expect ~52 errors.**

- [ ] **Step 3: Annotate until clean** (same rules as Task 2). Define a small `TypeAlias` for a repeated tuple return type only if the same tuple type appears 3+ times; otherwise inline.

- [ ] **Step 4: VERIFY** (AST check on the four files).

- [ ] **Step 5: Commit** `types: type the data package`.

---

### Task 4: train_network

**Files:**
- Modify: `src/bif/train_network.py`, `pyproject.toml`

**Interfaces:**
- Consumes: typed `bif.data.*`, `bif.models.nn_3hidden`.
- Produces: typed `get_data`, `get_net`, `train` (imported by `featimp` and `run` as `get_data`, `get_net`, `train as train_network`), `get_args() -> argparse.Namespace`, `main() -> None`.

- [ ] **Step 1: Remove `bif.train_network` from the TEMPORARY list.**
- [ ] **Step 2: `uv run mypy`; expect ~26 errors.**
- [ ] **Step 3: Annotate until clean.** The file contains uncommitted trailing-comma edits by the user: keep them.
- [ ] **Step 4: VERIFY** (AST check on `src/bif/train_network.py`; trailing commas do not change the AST). Also run `uv run bif-train --dataset xor --mode train --train_epochs 3 --seed 0` from a temp dir and delete the generated checkpoint `data/checkpoints/xor_nn_LR_model0_epochs_3_acc_*.npy` afterwards.
- [ ] **Step 5: Commit** `types: type train_network`.

---

### Task 5: featimp

**Files:**
- Modify: `src/bif/featimp.py`, `pyproject.toml`

**Interfaces:**
- Consumes: typed `evaluation_metrics`, `models.*`, `train_network.get_data`.
- Produces: typed `test_get_switches`, `test_pruned`, `test_pruned_syn`, `train_switches` (imported by `run`).

- [ ] **Step 1: Remove `bif.featimp` from the TEMPORARY list.**
- [ ] **Step 2: `uv run mypy`; expect ~41 errors** (largest file, 838 lines; work top to bottom).
- [ ] **Step 3: Annotate until clean.** Nested helper functions and closures need annotations too.
- [ ] **Step 4: VERIFY** (AST check on `src/bif/featimp.py`; the smoke test exercises this path with xor). Also run `uv run bif --dataset orange_skin --seed 0` from a temp dir and compare its `mcc` log line with the same run at `BASE_SHA` (`git worktree add /tmp/bif-base BASE_SHA`, `uv run --project /tmp/bif-base bif --dataset orange_skin --seed 0`; remove the worktree afterwards). They must be identical.
- [ ] **Step 5: Commit** `types: type featimp`.

---

### Task 6: run

**Files:**
- Modify: `src/bif/run.py`, `pyproject.toml`

**Interfaces:**
- Consumes: typed `featimp`, `train_network`.
- Produces: typed `get_args() -> argparse.Namespace`, `write_to_csv(...) -> None`, `main() -> None` (entry point `bif = "bif.run:main"`).

- [ ] **Step 1: Remove `bif.run` from the TEMPORARY list.**
- [ ] **Step 2: `uv run mypy`; expect ~17 errors.**
- [ ] **Step 3: Annotate until clean.**
- [ ] **Step 4: VERIFY** (AST check on `src/bif/run.py`; additionally `uv run bif --dataset adult_short --seed 0 --load_params 0 --epochs 1 --num_Dir_samples 20` from a temp dir runs without error).
- [ ] **Step 5: Commit** `types: type run`.

---

### Task 7: mnist_utils and switch_model_wrapper

**Files:**
- Modify: `src/bif/mnist/mnist_utils.py`, `src/bif/mnist/switch_model_wrapper.py`, `pyproject.toml`

**Interfaces:**
- Consumes: Task 1 override block (`torchvision` is ignored-missing, so values from it are `Any`).
- Produces: typed `BinarizedMnistDataset`, `train_classifier`, `test_classifier_epoch`, `plot_switches`, `load_two_label_mnist_data`, `make_select_loader` (from `mnist_utils`) and the names imported by `switch_mnist_featimp` from `switch_model_wrapper` (read its import block, lines ~22-30, to list them).

- [ ] **Step 1: Remove both modules from the TEMPORARY list.**
- [ ] **Step 2: `uv run mypy`; expect ~82 errors** (mnist_utils 51, switch_model_wrapper 31).
- [ ] **Step 3: Annotate until clean.** Dataset subclasses: `__getitem__` returns a `tuple[torch.Tensor, int]` or what the code returns; `__len__ -> int`.
- [ ] **Step 4: VERIFY.** The smoke test does not cover MNIST; the AST check on both files is the safety net. Additionally, if `data/MNIST` exists locally, nothing else to run; otherwise do not download MNIST.
- [ ] **Step 5: Commit** `types: type mnist_utils and switch_model_wrapper`.

---

### Task 8: mnist entry modules

**Files:**
- Modify: `src/bif/mnist/mnist_posthoc_accuracy_eval.py`, `src/bif/mnist/switch_mnist_featimp.py`, `pyproject.toml`

**Interfaces:**
- Consumes: typed `mnist_utils`, `switch_model_wrapper`.
- Produces: typed `test_posthoc_acc`, `main() -> None` in both modules (entry points `bif-mnist`, `bif-mnist-posthoc`).

- [ ] **Step 1: Remove both modules from the TEMPORARY list.** This empties the list; delete the whole `[[tool.mypy.overrides]]` TEMPORARY block including its comment in the same step.
- [ ] **Step 2: `uv run mypy`; expect ~49 errors.**
- [ ] **Step 3: Annotate until clean.**
- [ ] **Step 4: VERIFY** (AST check on both files; `uv run bif-mnist --help` works from a temp dir and lists `--seed`; do not run `bif-mnist-posthoc` — it has no argparse and would download MNIST).
- [ ] **Step 5: Commit** `types: type mnist entry points and drop temporary overrides`.

---

### Task 9: final cleanup and documentation

**Files:**
- Modify: `pyproject.toml` (only if needed), `README.md`, `REFACTOR_PROBLEMS.md`, `docs/superpowers/specs/2026-10-26-bif-typing-design.md` (only if reality differs)

- [ ] **Step 1: Confirm no TEMPORARY block remains** and `grep -rn "type: ignore" src tests` lists only entries with an error code and reason; list them in the report.
- [ ] **Step 2: Add a short "Development" snippet to README.md** (English) under "Repository layout": `uv run mypy`, `uv run ruff check`, `uv run pytest`, `uv run pre-commit run --all-files`.
- [ ] **Step 3: Update `REFACTOR_PROBLEMS.md`:** change the mypy bullet to say strict is enforced (hook passes); keep the bullets about real bugs found during typing (if any).
- [ ] **Step 4: Full VERIFY** against the commit before Task 1 (`BASE_SHA`) for all changed `src/bif` files (AST check on every file, exit 0), plus `uv run pre-commit run --all-files` clean.
- [ ] **Step 5: Commit** `docs: describe dev workflow, mypy strict enforced`.
