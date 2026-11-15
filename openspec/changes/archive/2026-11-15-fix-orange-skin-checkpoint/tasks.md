# Tasks

## 1. Wpis o checkpoincie z kodu papera

- [x] 1.1 Dopisać do REFACTOR_PROBLEMS.md (sekcja „Znalezione podczas reprodukcji”), że `orange_skin_nn_LR_model0_epochs_500_acc_1.00.npy` (dodany w `8e85656`, 2023-03, wskazany w `bif.py` autorów) był trenowany na `orange_skin_mean5`: na Syn2 accuracy 0.40 (zawsze klasa 0), na mean5 1.000. Dopisać też, że `featimp.main` i `train_network.test` wybierały plik przez `os.listdir`. Wpis wskazuje ten change jako naprawę (mapa → `acc_0.96`) i mówi, że plik zostaje w repo. Weryfikacja: wpis istnieje z obiema liczbami accuracy i commitem.

## 2. Jedna mapa modeli g

- [x] 2.1 Nowy moduł `src/bif/checkpoints.py`: `G_CHECKPOINTS` (dataset → nazwa pliku, orange_skin → `..._acc_0.96.npy`, reszta jak w obecnym `bif.run.checkpoints`), `LEGACY_G_CHECKPOINTS` (mapa sprzed zmiany, z komentarzem) i `g_checkpoint_path(dataset)`. `bif.run.checkpoints` budowany z nowej mapy (te same klucze, ścieżki jako `str`). Weryfikacja: `uv run pytest tests/test_run_api.py tests/test_smoke.py` przechodzi (referencja xor bez zmian).
- [x] 2.2 `featimp.main` i `train_network.test` używają `g_checkpoint_path` dla datasetów z mapy, a dla pozostałych zostaje pętla po `listdir`. Weryfikacja: test z podmienionym `os.listdir` (odwrócona kolejność plików) pokazuje, że wybrany plik dla xor i orange_skin się nie zmienia, a dla datasetu spoza mapy działa dotychczasowe wyszukiwanie.
- [x] 2.3 Test zgodności `tests/test_checkpoints.py`: dla xor, orange_skin, nonlinear_additive, syn4, syn5 i syn6 model z mapy ma na zbiorze testowym z `get_data` (seed 0, tryb eval) accuracy w granicy ±0.05 od `acc_X.XX` z nazwy pliku. Weryfikacja: test przechodzi. Z ręcznie podmienioną mapą orange_skin → `acc_1.00` test nie przechodzi (sprawdzone raz, bez commita).

## 3. Model g w rekordach `bif-reproduce`

- [x] 3.1 `runner._record` dopisuje `g_checkpoint` (nazwa pliku z mapy dla komórek tabelarycznych, `None` dla MNIST). Weryfikacja: test, że rekord xor z `execute` ma `g_checkpoint == "xor_nn_LR_model0_epochs_500_acc_0.97.npy"`, a rekord nieudany (NaN) ma to samo pole.
- [x] 3.2 `store.is_current(record)` (brak pola → `LEGACY_G_CHECKPOINTS`; MNIST i datasety spoza mapy zawsze aktualne); `done_keys` i `read_records(current_only=True)` pomijają nieaktualne rekordy. Weryfikacja: testy scenariuszy „Zmiana modelu g” (stary rekord orange_skin bez pola jest nieaktualny i przebieg liczy się ponownie bez `--force`) i „Rekord sprzed zapisu modelu g” (stary rekord xor bez pola jest aktualny); `read_records(current_only=False)` zwraca wszystkie.
- [x] 3.3 `report._fig2` bierze najnowszy aktualny rekord z `dirichlet` na seed. Weryfikacja: test raportu z dwoma rekordami tego samego seeda (stary i nowszy) pokazuje średnie wagi i Σσ tylko z nowszego; `test_report_is_deterministic` przechodzi.
- [x] 3.4 Brak regresji raportu. Weryfikacja: raport z obecnego `outputs/reproduction/results.jsonl` (do `--report-path` w scratchpadzie) różni się od `docs/reproduction/bif-paper-results.md` tylko wierszami Syn2 (status BRAK, n 0/5) i wierszem Syn2 w Rys. 2 (oraz zdaniem o tezie, które wymaga obu datasetów).

## 4. Przeliczenie i integracja

- [x] 4.1 Bramki: `uv run ruff check`, `uv run mypy`, `uv run pytest`, `uv run pre-commit run --all-files`. Weryfikacja: wszystkie przechodzą.
- [x] 4.2 `uv run bif-reproduce --cells orange_skin --jobs 2`, potem `uv run bif-reproduce --cells orange_skin --tune --jobs 2`, potem `uv run bif-reproduce --report`. Weryfikacja: 3 komórki Syn2 mają nowe rekordy z `g_checkpoint = orange_skin_nn_LR_model0_epochs_500_acc_0.96.npy` na seedach 0–4; wartości bazowe zgadzają się z design.md (global 1.000; inst-samp 0.017/0.044/0.061/0.056/0.042; inst-pe 0.562/0.517/0.599/0.538/0.563); `git diff` raportu zmienia tylko wiersze Syn2, Rys. 2 i nagłówek.

## Workflow follow-up

- Zarchiwizować change (`/opsx:archive`) i zacommitować razem z archiwum, jak poprzednie change'e.
