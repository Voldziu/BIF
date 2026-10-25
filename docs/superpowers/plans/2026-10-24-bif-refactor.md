# BIF refactor – plan wykonawczy

Źródło prawdy: `docs/superpowers/specs/2026-10-24-bif-refactor-design.md` (przeczytaj całość). Zadania wykonywane kolejno, każde kończy się commitem.

## Global Constraints

- Refaktor zmienia wygląd, pakietowanie i logowanie – **nie** wynik. Algorytm, hiperparametry, kolejność zużycia RNG bez zmian.
- Punkt odniesienia: xor z `torch.manual_seed(0)` daje mcc 0.3476 (commit `6b2dbb1`). Po każdym zadaniu, które dotyka kodu wykonywalnego, zweryfikuj to samo (przed Zadaniem 4 przez wywołanie `bif.run` z `torch.manual_seed(0)` w skrypcie pomocniczym, po nim przez `--seed 0`).
- Pliki przenosić przez `git mv`.
- Import modułu nie ma efektów ubocznych (brak tworzenia plików/katalogów, brak handlerów logowania).
- `experiments/` (comparison_methods, trade_offs): tylko przeniesienie + zmiana importów `publish_bif_tab.*` → `bif.*`; bez refaktoru.
- Mypy: nie zmieniać konfiguracji, nie typować.
- Poza zakresem: naprawa `feature_hyperparam.py`, zmiany algorytmu/domyślnych hiperparametrów/`--runs_num`.

## Task 1: Przeniesienie do `src/bif` i pakietowanie

Zgodnie ze specem (sekcje „Struktura repo” i „Pakietowanie”):
- `git mv` kodu wg drzewa ze specu (`run.py` = dawne `bif.py`; `data/*.py` → `src/bif/data/`; `models/` → `src/bif/models/`; mnist_* i switch_* → `src/bif/mnist/`; `utils/params.yml` → `src/bif/utils/`; `local_to_global.py`, `feature_hyperparam.py` → `src/bif/`). Dane (pliki bez kodu) do `data/` wg specu: `publish_bif_tab/data/{adult,synthetic}`, `code/checkpoints` → `data/checkpoints`, `models/bin_mnist_classifiers` → `data/checkpoints/bin_mnist_classifiers`, `code/rankings/global_ranks` → `data/rankings/global_ranks`. `comparison_methods` → `experiments/comparison_methods`, `publish_bif_tab/trade_offs` → `experiments/trade_offs`. Dodaj `__init__.py` tam, gdzie spec je wymienia (i w `data/`, `models/`, `mnist/`).
- Dodaj do pyproject `[build-system]` z `uv_build` i `[project.scripts]` ze specu; `[tool.ruff]` bez zmian (zmienia je Zadanie 5).
- Usuń wszystkie `sys.path.append`, importy absolutne `from bif.<pakiet>.<moduł> import ...`.
- `bif-train` / `bif-mnist` / `bif-mnist-posthoc`: blok `if __name__` → funkcja `main()` (zachowaj `if __name__ == "__main__": main()`). `bif.run` ma już `main()` – sprawdź.
- `params.yml` czytany przez `Path(__file__).parent`.
- Ścieżki danych/wyników mogą na razie zostać (zmienia je Zadanie 2), ale kod musi się importować jako pakiet.
- `uv sync`, potem weryfikacja: import wszystkich modułów `bif.*` z pustego katalogu tymczasowego (nic nie powstaje).
- Commit: `refactor: move code to src/bif package`.

## Task 2: `bif/paths.py` i mapowanie ścieżek

Zgodnie ze specem (sekcja „Ścieżki”): utwórz `src/bif/paths.py` dokładnie wg specu, zastąp wszystkie ścieżki względne/absolutne według tabeli mapowania (łącznie z covtype bez sprawdzania hostname, `sdgym_like.DATA_PATH`, MNIST `data_path`, rankingi `experiments/comparison_methods/<M>/ranks`, `bin_mnist_classifiers`). Nazwy plików bez zmian. Katalogi wyjściowe tworzone w `main()` (`mkdir(parents=True, exist_ok=True)`), nigdy przy imporcie. Zaktualizuj `.gitignore` (wpisy ze specu, usuń stare `publish_bif_tab/...`). Weryfikacja: kroki 1–4 ze specu („Weryfikacja”) uruchomione z innego katalogu niż root repo; mcc xor = 0.3476 przy `torch.manual_seed(0)`. Wygenerowane pliki w `outputs/` nie są commitowane. Commit: `refactor: centralise paths in bif.paths`.

## Task 3: Logowanie

Zgodnie ze specem (sekcja „Logowanie”): `src/bif/utils/logger.py` z `get_logger(name)` i `setup_logging(script_name)` (konsola INFO, plik DEBUG w `OUTPUTS_DIR/logs/`), `setup_logging` wołane na początku każdego `main()` (bif, bif-train, bif-mnist, bif-mnist-posthoc). Zamień **wszystkie** `print` w `src/bif` na logger wg tabeli mapowania poziomów (INFO/DEBUG/WARNING; komunikaty przed `sys.exit` bez zmian). `torch.set_printoptions(precision=4, sci_mode=False)` zostaje w `main()`. `print(tensor)` → `logger.debug("...: %s", tensor)`; RNG i obliczenia nietknięte. Weryfikacja: `grep -rn "print(" src/bif` puste; run xor tworzy log w `outputs/logs/`; import modułu nie dodaje handlerów; mcc 0.3476 (seed 0). Commit: `refactor: replace prints with logging`.

## Task 4: Seed

Zgodnie ze specem (sekcja „Seed”): `--seed` (default `None`) w `bif`, `bif-train`, `bif-mnist`; gdy podany: `random.seed`, `np.random.seed`, `torch.manual_seed` na początku `main()`; użyty seed lub „brak seeda” logowany INFO. Weryfikacja: `uv run bif --dataset xor --seed 0` daje mcc 0.3476; dwa uruchomienia z tym samym seedem dają identyczne wyniki; `bif-train --dataset xor --mode train --train_epochs 3 --seed 0` działa (wygenerowany checkpoint usunąć po teście). Commit: `feat: add --seed option`.

## Task 5: Ruff czysty w `src/bif`

Zgodnie ze specem (sekcja „Jakość kodu”): w `[tool.ruff]` dodaj `extend-exclude = ["experiments"]` i `ignore = ["E501"]`; `uv run ruff check --fix` + `ruff format` na `src/bif` do zera błędów. Nieużywane zmienne: usuwaj tylko przypisanie, wywołanie z efektem ubocznym (np. `register_hook`) zostaje. Poprawki potencjalnie zmieniające zachowanie (B023, E712, SIM*) rób ostrożnie. Pre-commit (`.pre-commit-config.yaml`) ma przechodzić na ruff; mypy nie zmieniamy – jeśli zawodzi z powodu odłożonego typowania, odnotuj w raporcie i nie naprawiaj. Weryfikacja: mcc xor 0.3476 (`--seed 0`) po zmianach, ponadto orange_skin i adult_short z lekkimi parametrami (spec, Weryfikacja pkt 2). Commit: `style: make src/bif ruff-clean`.

## Task 6: Porządki i dokumentacja

Zgodnie ze specem (sekcja „Porządki”): usuń `featimp_test.py` i `requirements.txt` jeśli jeszcze istnieją, przepisz w `README.md` tylko sekcje instalacji i uruchamiania (`uv sync`, `uv run bif --dataset xor`, nowe ścieżki danych, `experiments/`), zaktualizuj `REFACTOR_PROBLEMS.md` o świadomie pozostawione problemy (m.in. `feature_hyperparam.py`; zbadaj faktyczny stan, nie zgaduj). Usuń puste stare katalogi `publish_bif_tab/`. Weryfikacja końcowa: wszystkie 5 kroków ze specu „Weryfikacja”. Commit: `docs: update README and refactor notes`.
