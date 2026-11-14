# Spec Delta

## ADDED Requirements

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
