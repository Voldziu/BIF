# Tasks

## 1. Środowisko

- [x] 1.1 Python 3.12, `uv`, `pyproject.toml` i `uv.lock` (`af5bc87`)
- [x] 1.2 Usunięcie logiki wykonywanej przy imporcie, słowniki zamiast drabinek datasetów (`6b2dbb1`)
- [x] 1.3 Narzędzia ruff/mypy w pre-commit, usunięcie plików legacy (`f85c44b`)

## 2. Pakiet i ścieżki

- [x] 2.1 Przeniesienie kodu do `src/bif`, komendy konsolowe, importy absolutne (`aa80991`)
- [x] 2.2 `bif.paths` i zastąpienie wszystkich ścieżek, `.gitignore` (`85f6e1e`)

## 3. Logowanie i seed

- [x] 3.1 Zastąpienie `print` loggerem (`9acd1e0`)
- [x] 3.2 Opcja `--seed` (`3b0ee18`, `2ce9fef`)
- [x] 3.3 Leniwa konfiguracja loggera, jeden plik `outputs/logs/bif.log` (`45a2838`, `79c8362`)

## 4. Jakość i porządki

- [x] 4.1 Ruff czysty w `src/bif` (`c222ca0`)
- [x] 4.2 README, `REFACTOR_PROBLEMS.md` (`09625e2`)
- [x] 4.3 Porządek w `pyproject`, `.gitignore`, zbłąkany `sys.path` (`e88eb3f`)
- [x] 4.4 `feature_hyperparam.py` → `experiments/`, naprawione wywołanie `bif.run` (`76c5095`)
- [x] 4.5 Smoke test xor z `--seed 0`, pytest w grupie dev (`aebfa94`)
