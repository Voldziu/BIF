# Tasks

## 1. Pomiar i kalibracja (przed zmianą harmonogramu)

- [ ] 1.1 Worker mierzy `group_seconds` i `group_max_rss_mb` (normalizacja `ru_maxrss` macOS/Linux, `null` przy `--jobs 1`), pula z `max_tasks_per_child=1`, pola dopisywane do rekordów i pomijane w `run_key`. Weryfikacja: test przy `--jobs 2`: rekordy xor mają oba pola > 0; test wznawiania przechodzi bez zmian; starszy rekord bez pól dalej się wczytuje.
- [ ] 1.2 Zmierzyć szczytowy RSS po jednym przebiegu na każdy (dataset, wariant) i MNIST, na `--jobs 2`, gdy na maszynie nic innego nie liczy. Wyniki do tabeli w design.md (sekcja Context). Weryfikacja: tabela z RSS dla xor, orange_skin, nonlinear_additive, syn4–6, adult, credit (global, samp, pe) i MNIST.

## 2. Szacunek pamięci i kolejność

- [ ] 2.1 Funkcja `estimate_gb(group)` (S, `n_test` per dataset, stałe `BASE`/`K_TRAIN`/`K_TEST` z pomiaru 1.2 plus 20% zapasu, stała dla MNIST). Weryfikacja: test, że `n_test` z tabeli zgadza się z rozmiarem zbioru testowego po załadowaniu danych (synthetic, adult); test, że szacunek każdego zmierzonego przebiegu z 1.2 jest ≥ zmierzonego RSS.
- [ ] 2.2 Funkcja kosztu i sortowanie LPT z deterministycznymi remisami. Weryfikacja: test, że grupy credit poprzedzają xor i że dwie listy grup w różnej kolejności dają tę samą kolejność wynikową.

## 3. Harmonogram z budżetem

- [ ] 3.1 Przepisać `execute` na jedną pulę z ręcznym podawaniem zadań: budżet `--mem-budget` (domyślnie 70% fizycznego RAM), limit `--jobs` i `--mnist-jobs`, grupa ponad budżet uruchamiana samotnie z ostrzeżeniem, ponawianie po `BrokenProcessPool` zachowane. Weryfikacja: testy z podmienionym workerem i podmienionym szacunkiem dla scenariuszy ze speca (ciężkie ograniczone do 3, lekkie do 9, grupa ponad budżet sama); istniejące testy `--jobs 1` == `--jobs 4` i `test_dead_worker_groups_are_retried` przechodzą.
- [ ] 3.2 Opcja `--mem-budget` w `bif-reproduce` i logowanie budżetu, szacunków oraz maksymalnego jednoczesnego szacunku w toku. Weryfikacja: `uv run bif-reproduce --list` działa; test parsowania opcji; log serii testowej zawiera budżet.

## 4. Zamrożenie modelu g

- [ ] 4.1 W `featimp.train_switches` przy `set_hooks` zastąpić hooki `grad * 0` przez `requires_grad_(False)` na parametrach fc1, fc2 i fc4 (BatchNorm bez zmian). Weryfikacja: `uv run pytest tests/test_smoke.py` (referencja xor przy 6 wątkach) i `tests/test_reproduce_runner.py::test_runner_matches_bif_reference` (2 wątki) przechodzą.
- [ ] 4.2 Test `tests/test_recompute_saved.py` (tylko przy `BIF_SLOW=1`, pomijany bez pliku wyników): przeliczenie po jednym bazowym rekordzie seeda 0 z każdego wariantu (global, inst-samp, inst-pe, local-params, local-paper-b1) i MNIST z `outputs/reproduction/results.jsonl` daje identyczne wartości. Weryfikacja: `BIF_SLOW=1 uv run pytest tests/test_recompute_saved.py` przechodzi. Gdy nie przechodzi, wycofać 4.1 i opisać różnicę w REFACTOR_PROBLEMS.md.
- [ ] 4.3 Wpis w REFACTOR_PROBLEMS.md o hookach zerujących gradient w kodzie z papera i o tym, że BatchNorm modelu g nie jest zamrożony. Weryfikacja: wpis istnieje.

## 5. Dokumentacja i pomiar efektu

- [ ] 5.1 README, sekcja reprodukcji: `--mem-budget`, zalecenia dla 24 GB RAM, wyjaśnienie, że więcej procesów nie przyspiesza przy braku pamięci. Weryfikacja: komendy z README uruchomione dokładnie tak, jak zapisano.
- [ ] 5.2 Bramki: `uv run ruff check`, `uv run mypy`, `uv run pytest`, `uv run pre-commit run --all-files`. Weryfikacja: wszystkie przechodzą.
- [ ] 5.3 Zmierzyć efekt: pełna macierz bazowa w osobnym pliku wyników (`--results`) z domyślnymi ustawieniami. Porównać czas ściany z 75 min oraz brak swapu (`sysctl vm.swapusage` przed i po). Wartości metryk MUST być identyczne z `outputs/reproduction/results.jsonl` dla każdej pary (komórka, seed). Weryfikacja: skrypt porównujący oba pliki nie zgłasza różnic; czas i swap wpisane do README.

## Workflow follow-up

- Zarchiwizować po `reproduce-paper-bif-results` (`/opsx:archive`), bo delta dodaje wymagania do capability `paper-reproduction` tworzonej w tamtym change'u.
