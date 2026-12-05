# Tasks

## 1. Liczenie granicy

- [x] 1.1 Moduł `src/bif/reproduce/oracle.py`: `evaluate_subset` (protokół `test_pruned`: model g w trybie train, uzupełnianie średnią z `X_test`), `oracle_bound(dataset, k)` (pełny przegląd `itertools.combinations`, pierwszy zbiór wygrywa remis) i `compute_oracle(datasets, ks, threads)` (wpisy z polami z design.md, decyzja 2). Dataset bez danych jest pomijany z ostrzeżeniem. Weryfikacja: test w `tests/test_reproduce_oracle.py`, że dla adult i zbiorów (10,), (4, 5, 10), (4, 5, 10, 11, 12) `evaluate_subset` daje accuracy identyczne z `featimp.test_pruned` przy S z tymi cechami na pierwszych k miejscach; test, że `oracle_bound("adult_short", 1)` równa się maksimum `evaluate_subset` po pojedynczych cechach i wskazuje jego indeks.
- [x] 1.2 Opcja `--oracle` w `bif-reproduce`: liczy granice dla adult_short i credit, k = 1, 3, 5, przy `--threads-per-job`, i zapisuje `oracle.json` obok pliku wyników; działa razem z `--report` (najpierw granica). Weryfikacja: test z podmienionym `compute_oracle`, że plik powstaje w `<results>.parent` i jest czytany przez raport; `uv run bif-reproduce --list` działa bez zmian.

## 2. Sekcja raportu

- [x] 2.1 `report.render(..., oracle=None)` i sekcja „Tab. 2 – górna granica global (informacyjnie)” wg decyzji 3: granica, najlepsze cechy, paper, nasze global (bazowe / po strojeniu), uwaga „paper > granica”. Wpisy z innym `g_checkpoint` lub inną liczbą wątków są pomijane; bez wpisów sekcja podaje `uv run bif-reproduce --oracle`. `cli` wczytuje plik, jeśli istnieje. Weryfikacja: testy w `tests/test_reproduce_report.py` dla scenariuszy „Paper powyżej granicy” (adult k = 1: granica 0.776, paper 0.782 → uwaga obecna, status komórki bez zmian), „Brak policzonej granicy” (bez pliku i z nieaktualnym `g_checkpoint` → komenda w sekcji); `test_report_is_deterministic` przechodzi.
- [x] 2.2 Brak regresji: raport z obecnego `results.jsonl` bez `oracle.json` różni się od `docs/reproduction/bif-paper-results.md` tylko nową sekcją. Weryfikacja: diff w scratchpadzie.
- [x] 2.3 README, sekcja reprodukcji: `--oracle` (co liczy, ok. 45 s, plik wynikowy, że nie zmienia statusów). Weryfikacja: komenda z README uruchomiona dokładnie tak, jak zapisano.

## 3. Uruchomienie i integracja

- [x] 3.1 Bramki: `uv run ruff check`, `uv run mypy`, `uv run pytest`, `uv run pre-commit run --all-files`. Weryfikacja: wszystkie przechodzą.
- [x] 3.2 `uv run bif-reproduce --oracle --report`. Weryfikacja: `oracle.json` ma granice i zbiory cech równe pomiarowi z design.md (2 wątki); sekcja w `docs/reproduction/bif-paper-results.md` oznacza adult k = 1 i credit k = 1 jako „paper > granica”, a k = 3 i 5 nie; `git diff` raportu dodaje tylko sekcję granicy.

## Workflow follow-up

- Zarchiwizować change (`/opsx:archive`) i zacommitować razem z archiwum.
