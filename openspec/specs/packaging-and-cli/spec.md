# packaging-and-cli Specification

## Purpose
Określa, jak pakiet `bif` się instaluje i uruchamia oraz gdzie leżą kod, dane wejściowe i wygenerowane artefakty, tak by eksperymenty dało się uruchamiać z dowolnego katalogu.

## Requirements

### Requirement: Instalacja przez uv
Projekt SHALL wymagać Pythona >= 3.12 i instalować się poleceniem `uv sync` z katalogu głównego repozytorium, razem z zależnościami i pakietem `bif` w trybie editable. Zależności MUST być zdefiniowane wyłącznie w `pyproject.toml` i zablokowane w `uv.lock`.

#### Scenario: Świeża instalacja
- **WHEN** użytkownik uruchamia `uv sync` w sklonowanym repozytorium
- **THEN** pakiet `bif` jest importowalny w środowisku projektu, a komendy `bif`, `bif-train`, `bif-mnist`, `bif-mnist-posthoc` są dostępne przez `uv run`

### Requirement: Komendy konsolowe
Pakiet SHALL udostępniać komendy: `bif` (główny przebieg BIF na danych tabelarycznych), `bif-train` (trening/test modelu g), `bif-mnist` (BIF na MNIST), `bif-mnist-posthoc` (trening klasyfikatora do oceny post hoc na MNIST). Pozostałe moduły MUST być uruchamialne przez `python -m bif.<moduł>`.

#### Scenario: Uruchomienie głównej komendy
- **WHEN** użytkownik uruchamia `uv run bif --dataset xor`
- **THEN** wykonuje się przebieg BIF dla datasetu xor i raportowany jest wynik MCC

### Requirement: Niezależność od katalogu roboczego
Wszystkie ścieżki do danych, checkpointów, wyników i `params.yml` MUST być rozwiązywane względem repozytorium/pakietu, a nie katalogu roboczego. Kod MUST NOT modyfikować `sys.path` ani zawierać ścieżek absolutnych specyficznych dla maszyny.

#### Scenario: Uruchomienie spoza repozytorium
- **WHEN** komenda `bif` jest uruchomiona z dowolnego innego katalogu (np. tymczasowego)
- **THEN** przebieg czyta dane z `data/` i zapisuje artefakty w `outputs/` repozytorium, z tym samym wynikiem co uruchomienie z katalogu głównego

### Requirement: Import bez efektów ubocznych
Import dowolnego modułu `bif.*` MUST NOT uruchamiać obliczeń ani tworzyć katalogów wyjściowych; jedynym dopuszczalnym efektem ubocznym jest przygotowanie pliku logu (patrz `logging`). Katalogi wyjściowe SHALL być tworzone dopiero przy uruchomieniu komendy.

#### Scenario: Import z pustego katalogu
- **WHEN** wszystkie moduły `bif.*` są importowane z pustego katalogu tymczasowego
- **THEN** import kończy się bez błędu, nie trenuje żadnego modelu i nie tworzy katalogów wyników ani checkpointów

### Requirement: Układ repozytorium
Repozytorium SHALL rozdzielać: kod pakietu w `src/bif/`, wyłącznie pliki danych w `data/` (w tym pretrenowane modele g w `data/checkpoints/` i `data/rankings/global_ranks`), artefakty generowane przez kod w `outputs/` (`checkpoints_bif/`, `rankings/`, `results/`, `logs/`), skrypty metod porównawczych i eksperymentów trade-off w `experiments/`. Katalog `outputs/` oraz dane pobierane ręcznie lub automatycznie MUST być ignorowane przez git.

#### Scenario: Artefakty przebiegu
- **WHEN** przebieg `bif` zapisuje przełączniki, rankingi i wyniki
- **THEN** pliki trafiają do `outputs/` i nie pojawiają się w `git status`

#### Scenario: Dane pobierane
- **WHEN** użytkownik umieszcza credit w `data/Kaggle_Credit/creditcard.csv`, a intrusion/MNIST są pobierane do `data/sdgym/` i `data/MNIST/`
- **THEN** pliki te są ignorowane przez git

### Requirement: Hiperparametry z pliku
Komenda `bif` SHALL domyślnie (`--load_params 1`) stosować hiperparametry per dataset z `src/bif/utils/params.yml`; przy `--load_params 0` MUST używać wartości z linii poleceń (`--lr`, `--epochs`, `--batch`, …).

#### Scenario: Nadpisanie parametrów
- **WHEN** użytkownik uruchamia `uv run bif --dataset adult_short --load_params 0 --epochs 1 --num_Dir_samples 20`
- **THEN** przebieg używa podanych wartości zamiast tych z `params.yml`
