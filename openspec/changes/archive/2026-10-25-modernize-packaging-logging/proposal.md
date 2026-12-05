# Proposal

> Zmiana zrealizowana retrospektywnie na gałęzi `refactor` (commity `af5bc87`…`aebfa94`, 2026-10-24 – 2026-10-26).
> Pierwotne dokumenty: `docs/superpowers/specs/2026-10-24-bif-refactor-design.md`, `docs/superpowers/plans/2026-10-24-bif-refactor.md`.

## Why

Kod towarzyszący paperowi *Bayesian Importance of Features (BIF)* (Adamczewski, Harder, Park, arXiv:2010.13872, fork bazowy `master`, commit `7824b50`) działał tylko na starym Pythonie, opierał się na `sys.path.append`, ścieżkach względnych do katalogu roboczego (oraz zahardkodowanych ścieżkach z klastra autora), `print` zamiast logowania i nie dawał się powtarzalnie seedować. Praca magisterska ma odtworzyć eksperymenty z papera i dodać nowe metody, więc potrzebna jest nowoczesna, instalowalna i powtarzalna baza – bez zmiany tego, co kod liczy.

## What Changes

- Python 3.12 + `uv` (`pyproject.toml`, `uv.lock`); kod nie wykonuje logiki przy imporcie.
- Układ `src/`: pakiet `bif` (`src/bif/{data,models,mnist,utils}`), dane wyłącznie w `data/`, wszystko generowane w `outputs/` (ignorowane przez git), metody porównawcze i eksperymenty trade-off w `experiments/`.
- Komendy konsolowe `bif`, `bif-train`, `bif-mnist`, `bif-mnist-posthoc`; importy absolutne `bif.*`, brak `sys.path.append`.
- Jedno źródło ścieżek (`bif.paths`), niezależne od katalogu roboczego; usunięte zahardkodowane ścieżki z klastra.
- Logowanie zamiast `print`: konsola `INFO`, plik `outputs/logs/bif.log` `DEBUG`.
- Opcja `--seed` w `bif` i `bif-train` (domyślnie brak seeda, jak dotąd); `bif-mnist` zachowuje domyślne `--seed 5`.
- Ruff czysty w `src/bif`, pre-commit (ruff + mypy), smoke test pytest (xor, `--seed 0` → mcc 0.3476388888888889).
- Porządki: usunięte `featimp_test.py`, `requirements.txt`; `feature_hyperparam.py` przeniesiony do `experiments/` i naprawiony; rejestr znanych problemów `REFACTOR_PROBLEMS.md`.
- Algorytm, hiperparametry (`params.yml`) i kolejność zużycia RNG bez zmian.

## Capabilities

### New Capabilities
- `packaging-and-cli`: instalacja pakietu, komendy konsolowe, układ repozytorium i rozwiązywanie ścieżek niezależne od cwd.
- `logging`: sposób raportowania przebiegu i wyników (konsola, plik logu, poziomy).
- `reproducibility`: seedowanie przebiegów i referencyjna wartość wyniku chroniąca przed zmianą obliczeń.
- `code-quality`: lint, formatowanie, sprawdzanie typów, hooki pre-commit i testy.
- `paper-experiments`: zakres eksperymentów z papera, które repozytorium odtwarza (datasety, metryki, metody porównawcze).

### Modified Capabilities
<!-- brak: pierwsza zmiana w repozytorium OpenSpec -->

## Impact

- Cały kod `publish_bif_tab/` przeniesiony (`git mv`) do `src/bif/`, `data/`, `experiments/`.
- Nowe pliki: `pyproject.toml`, `uv.lock`, `.python-version`, `.pre-commit-config.yaml`, `src/bif/paths.py`, `src/bif/utils/logger.py`, `src/bif/utils/seed.py`, `tests/test_smoke.py`, `REFACTOR_PROBLEMS.md`.
- Sposób uruchamiania zmienił się z `python bif.py` (z katalogu `code/`) na `uv run bif ...` z dowolnego katalogu.
- `experiments/` tylko przeniesione (importy `publish_bif_tab.*` → `bif.*`), wciąż TF1/keras, poza lintem i mypy.
