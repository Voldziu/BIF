# BIF – refaktor pakietowania i logowania

Data: 2026-10-24 · Gałąź: `refactor`

## Cel i ograniczenia

Kod towarzyszy paperowi. Refaktor zmienia **wygląd, pakietowanie i logowanie**, a nie to, co kod liczy.

- Algorytm, hiperparametry i kolejność zużycia RNG pozostają bez zmian.
- Każda zmiana, która mogłaby wpłynąć na wynik, jest weryfikowana porównaniem z `torch.manual_seed(0)` (identyczne mcc/accuracy przed i po).
- Zakres: `publish_bif_tab/code` i `publish_bif_tab/data`. `comparison_methods` i `trade_offs` są tylko przenoszone (zmiana importów `publish_bif_tab.*` → `bif.*`), bez refaktoru.

Stan wyjściowy (commit `6b2dbb1`): kod działa na Pythonie 3.12, logika nie wykonuje się przy imporcie, drabinki datasetów zamienione na słowniki.

## Struktura repo

```text
BIF/
├── pyproject.toml
├── src/bif/
│   ├── __init__.py
│   ├── paths.py
│   ├── run.py                  # dawne bif.py
│   ├── featimp.py
│   ├── train_network.py
│   ├── evaluation_metrics.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── logger.py
│   │   └── params.yml          # dawne code/utils/params.yml
│   ├── data/                   # tab_dataloader, synthetic_data_loader, make_synthetic_datasets, sdgym_like
│   ├── models/                 # nn_3hidden, switch_MLP
│   └── mnist/                  # mnist_utils, switch_model_wrapper, switch_mnist_featimp, mnist_posthoc_accuracy_eval
├── data/                       # wyłącznie pliki, zero kodu
│   ├── adult/  synthetic/  Kaggle_Credit/  covtype/  sdgym/  MNIST/
│   ├── checkpoints/            # pretrenowane modele g (.npy, w tym old/) + bin_mnist_classifiers/
│   └── rankings/global_ranks
├── outputs/                    # ignorowane w git
│   ├── checkpoints_bif/  rankings/  results/  weights/  logs/
├── experiments/                # poza pakietem; wykluczone z ruff i mypy
│   ├── comparison_methods/     # INVASE, L2X, LIME, SHAP (z ich ranks/)
│   └── trade_offs/             # razem z adult.p, X/y_adult_for_fairness.npy, ReadMe.pdf
├── REFACTOR_PROBLEMS.md
└── README.md
```

Pliki przenoszone są przez `git mv`, żeby zachować historię. `local_to_global.py` i `feature_hyperparam.py` trafiają do `src/bif/` (ten drugi pozostaje niedziałający – patrz `REFACTOR_PROBLEMS.md`).

## Pakietowanie

- `[build-system]` z `uv_build`; `uv sync` instaluje projekt w trybie editable.
- Wszystkie `sys.path.append(...)` znikają; importy absolutne `from bif.data.tab_dataloader import ...`.
- `[project.scripts]`:
  - `bif = "bif.run:main"`
  - `bif-train = "bif.train_network:main"` (blok `if __name__` zamieniony na `main()`)
  - `bif-mnist = "bif.mnist.switch_mnist_featimp:main"`
  - `bif-mnist-posthoc = "bif.mnist.mnist_posthoc_accuracy_eval:main"`
- Pozostałe moduły uruchamiane przez `uv run python -m bif.<moduł>`.
- `params.yml` czytany względem modułu (`Path(__file__).parent`), nie cwd.

## Ścieżki – `bif/paths.py`

Jedno źródło ścieżek; nic nie zależy od katalogu, z którego uruchamia się skrypt.

```python
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
OUTPUTS_DIR = ROOT / "outputs"
EXPERIMENTS_DIR = ROOT / "experiments"
```

Mapowanie obecnych ścieżek:

| Dziś (względem cwd `publish_bif_tab/code`) | Po refaktorze |
| --- | --- |
| `checkpoints/...` | `CHECKPOINTS_DIR / ...` |
| `checkpoints_bif/`, `rankings/global/`, `rankings/local/`, `results/`, `weights/` | `OUTPUTS_DIR / ...` |
| `rankings/global_ranks` | `DATA_DIR / "rankings" / "global_ranks"` |
| `../data/synthetic/...`, `../data/Kaggle_Credit/...`, `data/adult/` | `DATA_DIR / ...` |
| `sdgym_like.DATA_PATH` (`data/data`) | `DATA_DIR / "sdgym"` |
| `/home/kamil/.../covtype/*.npy` (+ sprawdzanie hostname) | `DATA_DIR / "covtype" / "{train,test}.npy"` |
| `../../comparison_methods/<M>/ranks` | `EXPERIMENTS_DIR / "comparison_methods" / <M> / "ranks"` |
| `publish_bif_tab/code/rankings` (met=0) | `OUTPUTS_DIR / "rankings"` |
| MNIST `data_path='../data'` | `DATA_DIR` |
| `models/bin_mnist_classifiers/` | `CHECKPOINTS_DIR / "bin_mnist_classifiers"` |

Nazwy plików (np. `switches_{dataset}_batch_..._alpha_....pt`) pozostają bez zmian. Katalogi wyjściowe tworzone są w `main()` (`mkdir(parents=True, exist_ok=True)`), nigdy przy imporcie.

`.gitignore`: `outputs/`, `data/synthetic/*` (poza śledzonym `nonlinear_additive/`), `data/sdgym/`, `data/MNIST/`; usunięcie wpisów dla starych ścieżek `publish_bif_tab/...`.

## Logowanie – `bif/utils/logger.py`

- `get_logger(name: str) -> logging.Logger` – zwraca logger w hierarchii `bif.*`; przy pierwszym wywołaniu (zwykle przy imporcie) konfiguruje handlery loggera `bif` (jednorazowo):
  - konsola: poziom `INFO`, format krótki (`%(asctime)s %(levelname)s %(name)s: %(message)s`),
  - plik: poziom `DEBUG`, jedna stała ścieżka `OUTPUTS_DIR / "logs" / "bif.log"` (dopisywanie).
- Jedyny skutek uboczny importu: utworzenie `outputs/logs/` i otwarcie `bif.log` (katalog `outputs/` jest ignorowany w git).
- Zero `print` w `src/bif`.

Mapowanie printów na poziomy:

| Treść | Poziom |
| --- | --- |
| mcc, tpr/fdr, accuracy, mean median rank, epoka, running loss, „Loaded/saved …”, „Testing”, data/czas | `INFO` |
| zrzuty tensorów i macierzy (`S`, `phi`, `S[0:5]`, variance, means), `args`, kształty | `DEBUG` |
| „some Phis are NaN”, „sum of gamma samps are zero!” | `WARNING` |
| komunikaty przed `sys.exit(...)` | bez zmian (`sys.exit` z komunikatem) |

`torch.set_printoptions(precision=4, sci_mode=False)` pozostaje w `main()`, bo wpływa na format tensorów w logach.

## Seed

- Nowy argument `--seed` (domyślnie `None`) w `bif` i `bif-train`; `bif-mnist` miał już `--seed` z domyślną wartością 5 i zachowuje ją (wyjątek, żeby nie zmieniać dotychczasowej powtarzalności).
- `None` – zachowanie jak dziś (torch nieseedowany; numpy seedowany wewnątrz generatorów/loaderów jak dotychczas).
- Podany – `random.seed`, `np.random.seed`, `torch.manual_seed` na początku `main()`.
- Użyty seed (lub „brak seeda”) logowany na `INFO`.

## Jakość kodu

- Pre-commit (`.pre-commit-config.yaml`, hooki lokalne przez `uv run`): `ruff check --fix`, `ruff format`, `mypy`.
- Ruff: obecna konfiguracja (`line-length = 100`, `E,F,W,I,B,UP,SIM,C4,RUF`) + `ignore = ["E501"]` + `extend-exclude = ["experiments"]`. Cel: zero błędów w `src/bif`.
  - Nieużywane zmienne: usuwane jest tylko przypisanie, wywołanie z efektem ubocznym zostaje (np. `register_hook`).
  - Poprawki potencjalnie zmieniające zachowanie (B023, E712, SIM*) weryfikowane testem z seedem.
- Mypy: docelowo `strict = true` wszędzie; **egzekwowanie odłożone** – w tym refaktorze nie zmieniamy konfiguracji mypy ani nie typujemy kodu.

## Porządki

- Usunięte: `featimp_test.py` (stara kopia `featimp.py`), `requirements.txt` (źródłem zależności jest `pyproject.toml` + `uv.lock`).
- README: przepisane tylko sekcje instalacji i uruchamiania (`uv sync`, `uv run bif --dataset xor`, nowe ścieżki danych, `experiments/`); opisy eksperymentów i tabel bez zmian.
- `REFACTOR_PROBLEMS.md` – rejestr świadomie pozostawionych problemów (m.in. `feature_hyperparam.py`).

## Weryfikacja (po każdym kroku)

1. Import wszystkich modułów `bif.*` z pustego katalogu tymczasowego – brak utworzonych plików i katalogów.
2. `uv run bif --dataset xor` (lokalnie), `--dataset orange_skin` (globalnie), `--dataset adult_short` z lekkimi parametrami (`--load_params 0 ... --epochs 1 --num_Dir_samples 20`).
3. `uv run bif-train --dataset xor --mode train --train_epochs 3` (wygenerowany checkpoint usuwany po teście).
4. Porównanie z seedem: xor z `torch.manual_seed(0)` daje ten sam mcc co przed krokiem (punkt odniesienia: 0.3476 na `6b2dbb1`).
5. `uv run pre-commit run --all-files` – ruff czysty.

## Poza zakresem

- Typowanie i mypy strict (osobny etap).
- Refaktor kodu w `experiments/` (TF1/keras/backpack).
- Naprawa `feature_hyperparam.py` i innych pozycji z `REFACTOR_PROBLEMS.md`.
- Zmiany algorytmu, domyślnych hiperparametrów lub zachowania `--runs_num`.
