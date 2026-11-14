# Design

## Context

Stan wyjściowy: fork `master` (`7824b50`) – skrypty w `publish_bif_tab/code`, uruchamiane z tego katalogu, ścieżki względne (`checkpoints/`, `../data/...`), ścieżki z klastra autora (`/home/kamil/.../covtype`, sprawdzanie hostname), `print` do raportowania, brak seeda dla torcha. Commit `6b2dbb1` (Python 3.12, brak logiki przy imporcie, drabinki `if` po datasetach zamienione na słowniki) jest punktem odniesienia wyniku: xor z `torch.manual_seed(0)` → mcc 0.3476388888888889.

## Goals / Non-Goals

**Goals:**
- Instalowalny pakiet z komendami konsolowymi, uruchamialny z dowolnego katalogu.
- Jasny podział: kod (`src/bif`), dane wejściowe (`data/`), artefakty (`outputs/`), skrypty eksperymentów spoza pakietu (`experiments/`).
- Logowanie zamiast `print`, opcjonalny seed.
- Identyczne wyniki liczbowe przed i po refaktorze.

**Non-Goals:**
- Zmiany algorytmu, domyślnych hiperparametrów, kolejności zużycia RNG.
- Refaktor `experiments/` (TF1/keras/backpack).
- Naprawa błędów z kodu papera (tylko rejestr w `REFACTOR_PROBLEMS.md`).
- Typowanie (osobna zmiana `enforce-strict-typing`).

## Decisions

- **`uv` + `uv_build`, układ `src/`** – `uv sync` instaluje pakiet editable; alternatywa (zostawienie skryptów z `sys.path`) odrzucona, bo wymuszała konkretny cwd.
- **`bif.paths`** – `ROOT = Path(__file__).resolve().parents[2]`, z niego `DATA_DIR`, `CHECKPOINTS_DIR`, `OUTPUTS_DIR`, `EXPERIMENTS_DIR`. Nazwy plików (np. `switches_{dataset}_batch_..._alpha_....pt`) bez zmian. Mapowanie starych ścieżek – tabela w pierwotnym dokumencie projektowym.
- **Katalogi wyjściowe tworzone w `main()`**, nigdy przy imporcie.
- **Logger `bif.*` konfigurowany leniwie** przy pierwszym `get_logger` (commit `45a2838` zastąpił pierwotny plan `setup_logging(script_name)` i plik per skrypt jednym plikiem `outputs/logs/bif.log`). Moduły uruchamiane jako `__main__` są wpinane w hierarchię `bif`. Poziomy: wyniki/epoki/„saved…” → `INFO`; zrzuty tensorów, `args`, kształty → `DEBUG`; „some Phis are NaN”, „sum of gamma samps are zero!” → `WARNING`; komunikaty przed `sys.exit` bez zmian.
- **`--seed` domyślnie `None`** – zachowuje dotychczasową niepowtarzalność; podany seeduje `random`, `numpy`, `torch` na początku przebiegu. `bif-mnist` miał już `--seed 5` i go zachowuje.
- **Weryfikacja równoważności** po każdym kroku: mcc xor z seedem 0 równe referencji; import wszystkich modułów z pustego katalogu nie tworzy plików.
- **Ruff**: `line-length = 100`, reguły `E,F,W,I,B,UP,SIM,C4,RUF`, `ignore E501`, `extend-exclude experiments`; hooki z `--force-exclude`, bo pre-commit przekazuje pliki jawnie.

## Risks / Trade-offs

- Smoke test pokrywa tylko ścieżkę xor; pozostałe datasety sprawdzane ręcznie (orange_skin, adult_short z lekkimi parametrami).
- Import `bif.utils.logger` tworzy `outputs/logs/` przy pierwszym `get_logger` – świadomie zaakceptowany jedyny efekt uboczny.
- `get_data` z zbłąkanym apostrofem zawsze regeneruje dane syntetyczne; naprawa zmieniłaby zużycie RNG, więc zostawiona (patrz `REFACTOR_PROBLEMS.md`).
