# Proposal

> Zmiana zrealizowana retrospektywnie na gałęzi `refactor` (commity `ab368a9`…`2917b97`, 2026-10-26).
> Pierwotne dokumenty: `docs/superpowers/specs/2026-10-26-bif-typing-design.md`, `docs/superpowers/plans/2026-10-26-bif-typing.md`.

## Why

Po refaktorze pakietu `mypy --strict` zgłaszał 297 błędów w 15 plikach (głównie brak adnotacji i stubów). Przed dodawaniem nowych metod do pracy magisterskiej kod ma mieć pełne typy, żeby zmiany w rdzeniu BIF były bezpieczne, a typowanie przy okazji ujawniło ukryte błędy w kodzie papera.

## What Changes

- `mypy` w trybie `strict` globalnie dla `src/bif` i `tests/`, egzekwowany hookiem pre-commit (`pass_filenames: false`).
- Adnotacje typów we wszystkich modułach (`argparse.Namespace`, `torch.Tensor`, `np.ndarray` bez kształtów; składnia 3.12).
- Stuby w grupie dev (`pandas-stubs`, `types-pyyaml`); `ignore_missing_imports` tylko dla `sklearn.*` i `torchvision.*`.
- Marker `src/bif/py.typed`.
- Wyłącznie adnotacje: błędy z kodu papera ujawnione przez typy wpisane do `REFACTOR_PROBLEMS.md`, nie naprawione.

## Capabilities

### New Capabilities
<!-- brak -->

### Modified Capabilities
- `code-quality`: dochodzi wymóg ścisłego sprawdzania typów i marker `py.typed`.

## Impact

- Wszystkie moduły `src/bif/**` i `tests/` (tylko adnotacje i importy typów).
- `pyproject.toml` (`[tool.mypy]`, grupa dev), `.pre-commit-config.yaml`.
- `REFACTOR_PROBLEMS.md`: sekcja „Znalezione podczas typowania”.
