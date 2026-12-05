# code-quality Specification

## Purpose
Określa automatyczne bramki jakości kodu pakietu `bif`: lint, formatowanie, sprawdzanie typów, hooki pre-commit i testy.

## Requirements

### Requirement: Lint i formatowanie
Kod w `src/bif` i `tests/` MUST przechodzić `ruff check` (reguły `E,F,W,I,B,UP,SIM,C4,RUF`, bez `E501`, długość linii 100) oraz `ruff format`. Katalog `experiments/` SHALL być wyłączony z lintu, także gdy pliki są przekazywane jawnie.

#### Scenario: Ruff na całym repo
- **WHEN** uruchomiono `uv run ruff check`
- **THEN** nie ma błędów, a pliki z `experiments/` nie są sprawdzane

### Requirement: Hooki pre-commit
Repozytorium SHALL definiować lokalne hooki pre-commit uruchamiane przez `uv run`: `ruff check --fix`, `ruff format` i `mypy`.

#### Scenario: Pełny przebieg hooków
- **WHEN** uruchomiono `uv run pre-commit run --all-files`
- **THEN** wszystkie hooki kończą się sukcesem

### Requirement: Smoke test
`uv run pytest` SHALL uruchamiać test dymny, który wywołuje `bif --dataset xor --seed 0` z katalogu tymczasowego i sprawdza wartość referencyjną MCC.

#### Scenario: Test dymny
- **WHEN** uruchomiono `uv run pytest`
- **THEN** test xor przechodzi (MCC = 0.3476388888888889), co potwierdza też niezależność od cwd

### Requirement: Ścisłe sprawdzanie typów
Kod w `src/bif` i `tests/` MUST przechodzić `mypy` w trybie `strict` bez wyjątków per moduł; jedynym dopuszczalnym poluzowaniem jest `ignore_missing_imports` dla bibliotek bez stubów (`sklearn`, `torchvision`). `experiments/` SHALL być wyłączone. Każde `# type: ignore` MUST mieć kod błędu i uzasadnienie.

#### Scenario: mypy na repozytorium
- **WHEN** uruchomiono `uv run mypy`
- **THEN** nie ma błędów, a pliki z `experiments/` nie są sprawdzane

#### Scenario: Commit z błędem typów
- **WHEN** commit wprowadza funkcję bez adnotacji w `src/bif`
- **THEN** hook mypy w pre-commit blokuje commit

### Requirement: Pakiet otypowany
Pakiet `bif` SHALL zawierać marker `py.typed`, aby kod korzystający z pakietu (np. nowe metody w `experiments/`) widział jego typy.

#### Scenario: Import typów z pakietu
- **WHEN** zewnętrzny moduł sprawdzany przez mypy importuje `bif.featimp`
- **THEN** mypy używa adnotacji z pakietu zamiast traktować go jako nieotypowany

### Requirement: Testy serii przebiegów
Zestaw testów SHALL sprawdzać, że przebieg z seedem zapisuje checkpoint z sufiksem seeda i wiersz CSV zakończony seedem oraz że `--runs_num 2 --seed 0` daje dwa przebiegi (pierwszy z referencyjnym MCC), linię podsumowania i pliki dla obu seedów.

#### Scenario: Testy serii
- **WHEN** uruchomiono `uv run pytest`
- **THEN** testy seeda w nazwach plików/CSV i pętli `--runs_num` przechodzą

### Requirement: Testy regresji zgodności
Zestaw testów SHALL zawierać lekkie przebiegi lokalne dla syn4 (dane nierówne) i syn6 (dane jednorodne), test budowy tablicy cech prawdziwych oraz przebieg `bif-mnist` na CPU, pomijany, gdy dane MNIST nie zostały pobrane.

#### Scenario: Testy zgodności
- **WHEN** uruchomiono `uv run pytest` z pobranym MNIST
- **THEN** testy syn4, syn6, tablic nierównych i MNIST na CPU przechodzą

#### Scenario: Brak danych MNIST
- **WHEN** uruchomiono `uv run pytest` bez `data/MNIST/raw`
- **THEN** test MNIST jest pominięty, a pozostałe przechodzą
