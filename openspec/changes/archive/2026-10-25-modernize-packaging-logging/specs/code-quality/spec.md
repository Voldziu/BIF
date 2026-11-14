# Spec Delta

## Purpose

Określa automatyczne bramki jakości kodu pakietu `bif`: lint, formatowanie, sprawdzanie typów, hooki pre-commit i testy.

## ADDED Requirements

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
