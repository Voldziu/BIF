# BIF – typowanie i mypy strict

Data: 2026-10-26 · Gałąź: `refactor`

## Cel i ograniczenia

Cel: `mypy --strict` czyste w `src/bif` i `tests/`, egzekwowane hookiem pre-commit.

- Wyłącznie adnotacje. Algorytm, hiperparametry i kolejność zużycia RNG bez zmian.
- Jeśli typowanie ujawni prawdziwy błąd w kodzie z papera, nie naprawiamy go, tylko wpisujemy do `REFACTOR_PROBLEMS.md`.
- `# type: ignore[kod]` tylko z kodem błędu i jednozdaniowym powodem w komentarzu.
- Stan wyjściowy (`aebfa94`+): `mypy src/bif` daje 6 błędów (głównie brak stubów), `mypy --strict` daje 297 błędów w 15 plikach (107 `no-untyped-def`, 118 `no-untyped-call` – kaskada, 43 `arg-type`).

## Decyzje

| Temat | Decyzja |
| --- | --- |
| Strategia | Stopniowo: zielony mypy od razu, strict wchodzi moduł po module. |
| Zakres | `src/bif` + `tests/`; `experiments/` wykluczone (jak w ruff). |
| Biblioteki bez stubów | Dostępne stuby do grupy dev (`types-PyYAML`, `pandas-stubs`, …); reszta `ignore_missing_imports` per moduł w overrides. |
| `args` | `argparse.Namespace`, bez dataclass. |
| Tablice i tensory | `torch.Tensor`, `np.ndarray` bez kształtów i dtype. |
| Składnia | Python 3.12 (`X | None`, `list[int]`). |
| Egzekwowanie | Hook mypy w pre-commit blokuje commity. |
| `py.typed` | Tak, `src/bif/py.typed`. |

## Konfiguracja

- `[tool.mypy]`: `python_version = "3.12"`, `files = ["src/bif", "tests"]`, `exclude = ["experiments"]`, `strict = true` globalnie od początku.
- Moduły jeszcze nieotypowane dostają tymczasowe poluzowanie w `[[tool.mypy.overrides]]` (lista modułów z wyłączonymi regułami strict). W każdym kroku moduł znika z listy; po ostatnim kroku lista jest usunięta. (Odwrotność „strict per moduł”, bo `strict` nie da się ustawić w override.)
- Overrides `ignore_missing_imports = true` dla bibliotek bez stubów (`sklearn`, `torchvision`, `scipy`, `matplotlib`, `seaborn`, …); lista końcowa wynika z rzeczywistych błędów `import-untyped`.
- Hook `mypy` w `.pre-commit-config.yaml`: `pass_filenames: false`, żeby `files` i `exclude` z konfiguracji obowiązywały (pre-commit przekazuje pliki jawnie i omija `exclude`).
- Stuby i narzędzia do grupy `dev` przez `uv add --dev`.

## Kroki (każdy to osobny commit)

0. Zielony mypy przy luźnych overrides dla wszystkich modułów: stuby, `py.typed`, konfiguracja, hook. Naprawia dzisiejsze 6 błędów.
1. Od liści do rdzenia, po jednym lub kilku modułach na krok: `paths`, `utils/*`, `evaluation_metrics`, `models/*`, `data/*`, `mnist/*`, `train_network`, `run`, `featimp`, `local_to_global`, `tests`.
2. Usunięcie listy overrides (zostaje tylko `strict = true` i `ignore_missing_imports`).

## Weryfikacja (po każdym kroku)

1. `uv run mypy` – brak błędów.
2. `uv run ruff check` i `uv run ruff format --check`.
3. `uv run pytest` (smoke test xor, mcc 0.3476388888888889).
4. Porównanie AST z usuniętymi adnotacjami: `ast.unparse` plików zmienionych w kroku musi być identyczny ze stanem sprzed kroku (po zdjęciu adnotacji i importów używanych tylko do typów). Smoke test pokrywa tylko ścieżkę xor, więc to zabezpiecza `mnist`, `data` i resztę.
5. Import wszystkich modułów `bif.*` z pustego katalogu.

## Poza zakresem

- Typowanie `experiments/`.
- Zmiana `args` na dataclass, typy tablic z kształtami (`NDArray[np.float64]`, `jaxtyping`).
- Naprawa błędów w kodzie z papera ujawnionych przez typy (tylko rejestr w `REFACTOR_PROBLEMS.md`).
