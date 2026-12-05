# Tasks

## 1. Refaktor `bif.run` i `bif-mnist` bez zmiany wyników

- [x] 1.0 Referencja per maszyna: `tests/reference_values.json` (odcisk środowiska → MCC xor `--seed 0`, wpis historyczny 0.3476388888888889 z adnotacją, wpis M5 Pro 0.35008333333333336 zweryfikowany na niezmienionym kodzie), helper odcisku w testach, `test_xor_seed0_mcc` i `test_runs_num_loops_over_seeds` porównują z referencją, skip z instrukcją dla nieznanej maszyny, zapis przez `BIF_RECORD_REFERENCE=1` bez nadpisywania; wpis w `REFACTOR_PROBLEMS.md` o zależności od maszyny i liczby wątków. Weryfikacja: `uv run pytest tests/test_smoke.py` przechodzi na M5 Pro; test helpera dla nieznanego odcisku zwraca brak wpisu (skip).
- [x] 1.1 Dodać `build_args(overrides, load_params)` w `src/bif/run.py`, przepiąć na niego `get_args()`. Weryfikacja: `uv run pytest tests/test_smoke.py::test_xor_seed0_mcc` przechodzi; nowy test `build_args({"dataset": "xor"}, True)` zwraca wartości z wpisu xor w `params.yml`, a `build_args(..., False)` zachowuje nadpisania.
- [x] 1.2 Rozdzielić `run_once` na `compute_switches` i `evaluate`, dodać `run_multi_k(args, ktops)`. Weryfikacja: smoke test xor przechodzi; nowy test `run_multi_k` dla `adult_short`, seed 0, `[3]` daje tę samą accuracy co `run_once` z `ktop_real=3` i `--seed 0`.
- [x] 1.3 `do_featimp_exp` i `local_switch_eval` w `src/bif/mnist/switch_mnist_featimp.py` mają zwracać listę dokładności; logowanie bez zmian. Weryfikacja: `uv run bif-mnist --no-cuda` loguje `accuracies: [...]` jak dotąd; `tests/test_smoke.py::test_bif_mnist_runs_on_cpu` przechodzi (przy obecnym `data/MNIST/raw`).
- [x] 1.4 Dopisać do `REFACTOR_PROBLEMS.md` kolizję nazw checkpointów lokalnych inst-samp/inst-pe (brak `point_estimate`/`kl_term` w nazwie). Weryfikacja: wpis istnieje w sekcji o kodzie z papera.

## 2. Referencje papera i kryterium zgodności

- [x] 2.1 Utworzyć `src/bif/reproduce/paper_reference.yml` z wierszami BIF z Tab. 1–5 papera (ułamki, σ albo `null`, pole `source`) oraz wartościami informacyjnymi z Rys. 2/Appendix C. Weryfikacja: test ładuje plik i sprawdza Syn3 inst-samp = 0.936, σ = 0.107; adult local k=5 = 0.823; MNIST k=1 = 0.788, σ = 0.038.
- [x] 2.2 Zaimplementować kryterium `status(mean, ref, sigma, metric)` z progami 0.02 / 0.01 / 0.01. Weryfikacja: testy jednostkowe scenariuszy ze speca (σ = 0 → ZGODNE dla 0.985; 0.70 → ROZNICA; LEPSZE; σ = `null`).

## 3. Macierz komórek i runner

- [x] 3.1 Zdefiniować macierz komórek (Tab. 1, Tab. 2 w wariantach `params`/`paper-b1`/global, Tab. 4) z wariantami według tabeli w design.md. Weryfikacja: test sprawdza liczbę komórek, brak global dla syn4–6 i to, że xor inst-pe ma lr/epochs/batch/alpha/num_Dir_samples z wpisu xor oraz `switch_nn=1`, `point_estimate=1`.
- [x] 3.2 Dodać zapis do `outputs/reproduction/results.jsonl` i wznawianie po kluczu (`cell_id`, hash `hparams`, `seed`) z opcją `--force`. Weryfikacja: test na tymczasowym katalogu wyjściowym, w którym drugie uruchomienie nie liczy już zapisanych przebiegów.
- [x] 3.3 Zaimplementować runner (tabelaryczne przez `run_multi_k`, MNIST przez `do_featimp_exp`, `set_seed` przed każdym przebiegiem) i komendę `bif-reproduce` z `--list`, `--cells`, `--seeds`, `--force` oraz wpisem w `[project.scripts]`. Weryfikacja: `uv run bif-reproduce --list` wypisuje komórki bez obliczeń; test, w którym komórka xor inst-samp dla seeda 0 z `threads` równym liczbie wątków referencji daje wartość referencyjną dla bieżącej maszyny.
- [x] 3.4 Po przebiegach global Syn1–3 liczyć z `state_dict` średnią, σ i Σσ Dirichleta i zapisywać je w JSONL. Weryfikacja: test dla xor global seed 0, w którym średnie sumują się do 1, a Σσ > 0.
- [x] 3.5 Dodać równoległość `--jobs N` (domyślnie `cpu_count // threads_per_job`), `--threads-per-job` (domyślnie 2, stosowane w każdym trybie, także `--jobs 1`, i zapisywane w rekordach razem z odciskiem środowiska) i `--mnist-jobs` (domyślnie 2): pula procesów `spawn`, zadanie = wszystkie warianty (dataset, seed), zapis JSONL tylko w procesie głównym, wcześniejsze pobranie MNIST, log postępu i błędów zadań. Weryfikacja: test xor i orange_skin (wszystkie warianty, seedy 0–1) daje identyczne wartości przy `--jobs 1` i `--jobs 4` z tym samym `--threads-per-job`; błąd jednego zadania nie przerywa pozostałych.
- [x] 3.6 Dopisać do `REFACTOR_PROBLEMS.md` równoległy zapis `dataset_nonlinear_additive.npy` przy `--jobs`. Weryfikacja: wpis istnieje obok istniejącego opisu tego pliku.
- [x] 3.7 Dodać `--tune`: siatka 18 konfiguracji (lr × alpha × epochs) na seedzie 0 tylko dla komórek tabelarycznych ROZNICA, zwycięzca na pełnej serii seedów, `hp_source=tuned`; zadania grupowane po (dataset, konfiguracja, seed) i liczone przez tę samą pulę. Weryfikacja: test z podmienionym ewaluatorem, w którym strojone są tylko komórki ROZNICA, a do serii trafia najlepsza konfiguracja.

## 4. Raport i dokumentacja

- [x] 4.1 Zaimplementować `--report`, który renderuje `docs/reproduction/bif-paper-results.md` (tabele w układzie Tab. 1, 2, 4; wynik bazowy i strojony; status BRAK dla brakujących; sekcja Rys. 2; legenda; commit i data). Weryfikacja: test na sztucznym JSONL porównuje wynik z oczekiwanym markdownem, a dwukrotne generowanie daje identyczny plik.
- [x] 4.2 README: sekcja „Reprodukcja wyników papera” (komendy `bif-reproduce`, `--jobs`, uruchamianie na MacBooku przez `caffeinate -i` przy zasilaniu, czas obliczeń, informacja, że GPU nie jest używane i dlaczego, przypomnienie o `git checkout -- data/synthetic/nonlinear_additive/`) oraz przygotowanie credit z OpenML 1597 (`uv run --with pyarrow`, `Class` jako int). Weryfikacja: komendy z README uruchomione dokładnie tak, jak zapisano, działają (`--list` i konwersja credit na skopiowanym pliku).
- [x] 4.3 Zaktualizować spec `paper-experiments` przez delta (credit z OpenML) i sprawdzić zmianę. Weryfikacja: `openspec validate reproduce-paper-bif-results --strict` przechodzi.

## 5. Pełny przebieg i bramki

- [x] 5.1 Bramki jakości. Weryfikacja: `uv run ruff check`, `uv run mypy`, `uv run pytest` i `uv run pre-commit run --all-files` przechodzą.
- [x] 5.2 Uruchomić lokalnie na MacBooku pełną macierz bazową (`caffeinate -i uv run bif-reproduce --cells all`), zanotować czas ściany i wygenerować raport. Weryfikacja: w `docs/reproduction/bif-paper-results.md` żadna komórka z zakresu nie ma statusu BRAK; `git status` nie pokazuje zmian w `data/synthetic/nonlinear_additive/` po przywróceniu pliku.
- [x] 5.3 Uruchomić lokalnie `caffeinate -i uv run bif-reproduce --tune` i ponownie wygenerować raport. Weryfikacja: każda komórka, która miała status ROZNICA, ma w raporcie wiersz „po strojeniu” z hiperparametrami.

## Workflow follow-up

- Omówić wyniki raportu (komórki ROZNICA po strojeniu) przed archiwizacją zmiany.
- Zarchiwizować zmianę przez `/opsx:archive` po akceptacji wyników.
