# Tasks

## 1. Wpis o błędach z kodu papera

- [x] 1.1 Dopisać do REFACTOR_PROBLEMS.md (sekcja „Znalezione podczas typowania” albo nowa sekcja o reprodukcji) trzy niezmienione błędy:
  - (a) KL pe-local w `featimp.loss_function` liczony wzorem globalnym po całym batchu (suma φ po batch × cechy, `hidden_dim` = d, a nie batch·d);
  - (b) `annealing_rate = beta_func(epoch)` przy `annealing_steps = 8000·epochs` w `featimp.train_switches`: 0 w epoce 0, później najwyżej 1/8000, przez co `BCE + 0·KLD` daje NaN, gdy φ → 0;
  - (c) `evaluation_metrics.create_rank` nadpisuje permutację łamiącą remisy, więc NaN w S daje ostatnie k cech i MCC −0.571 (Syn3), −0.180 (Syn4), 0.610 (Syn5).
  Wpis wskazuje ten change jako obejście (inst-pe bez KL plus strażnik) i stwierdza, że wzór nie jest naprawiany. Weryfikacja: wpis istnieje i podaje wszystkie trzy miejsca w kodzie oraz wartości MCC.

## 2. Wariant inst-pe bez KL

- [x] 2.1 W `src/bif/reproduce/cells.py` ustawić `VARIANTS["inst-pe"] = {"switch_nn": 1, "point_estimate": 1, "kl_term": 0}` i poprawić komentarz (Appendix B.1). Weryfikacja: w `tests/test_reproduce_runner.py::test_matrix` asercja, że `base_hparams` dla `t1/xor/inst-pe` i `t1/nonlinear_additive/inst-pe` ma `kl_term == 0`, oraz że `hp_hash` dla `t1/orange_skin/inst-pe` jest taki jak przed zmianą (wartość wpisana w test); `uv run pytest tests/test_reproduce_runner.py` przechodzi.

## 3. Strażnik nieskończonych przełączników w `bif`

- [x] 3.1 W `src/bif/run.py` dodać `NonFiniteSwitchesError(RuntimeError)` i sprawdzenie `torch.isfinite(S).all()` na końcu `compute_switches` (obie gałęzie, po uśrednieniu próbek). Komunikat ma podawać dataset, liczbę nieskończonych elementów i kształt S. Weryfikacja: nowy test w `tests/test_run_api.py`, który podmienia `bif.run.test_get_switches` na zwracające S z NaN i sprawdza, że `run_once`/`run_multi_k` rzucają `NonFiniteSwitchesError` i nie dopisują wiersza do CSV wyników.
- [x] 3.2 `bif.run.main` łapie `NonFiniteSwitchesError`, loguje błąd z numerem seeda i kończy się `sys.exit(1)`. Weryfikacja: test z podmienionym `run_once` (wyjątek) sprawdza kod wyjścia 1; ręcznie komenda z design.md (Syn3 inst-pe z `--kl_term 1`, `--load_params 0`) kończy się błędem zamiast MCC −0.571.
- [x] 3.3 Referencja nietknięta. Weryfikacja: `uv run pytest tests/test_smoke.py` przechodzi z wartością z `tests/reference_values.json` (M5 Pro: 0.35008333333333336).

## 4. Rekord nieudanego przebiegu i jego odczyt

- [x] 4.1 W `src/bif/reproduce/runner.py` `run_spec` łapie wyłącznie `NonFiniteSwitchesError` i zwraca po jednym rekordzie na każde k komórki z `value: None`, `failure: "nonfinite_switches"`, `failure_detail: str(e)`, bez `dirichlet`. Inne wyjątki dalej trafiają do `GroupResult.errors`. Weryfikacja: test z podmienionym `run_multi_k` (wyjątek): plik wyników ma rekordy nieudane z kluczem przebiegu; drugie `execute` bez `force` nic nie liczy, a z `force=True` liczy ponownie; zwykły wyjątek nie daje rekordu (istniejący `test_parallel_equals_sequential_and_isolates_errors` przechodzi).
- [x] 4.2 W `src/bif/reproduce/results.py` odczyt serii z rekordami `value: null`: najnowszy rekord (k, seed) wygrywa; `Series` zawiera tylko udane wartości; osobna funkcja zwraca k → zbiór nieudanych seedów. Weryfikacja: test, że porażka zastąpiona późniejszym sukcesem (i odwrotnie) daje właściwy wynik; rekordy bez pola `failure` czytają się jak dotąd.
- [x] 4.3 Status NIEUDANE: `criterion.Status` dostaje `"NIEUDANE"`; `series_status` zwraca go, gdy któryś z wymaganych seedów jest nieudany (pierwszeństwo przed BRAK/ZGODNE/LEPSZE/ROZNICA); `needs_tuning` stroi NIEUDANE jak ROZNICA. Weryfikacja: testy w `tests/test_reproduce_criterion.py` i `tests/test_reproduce_runner.py` dla scenariusza „Nieudany seed” (4 udane, 1 nieudany → NIEUDANE) i dla strojenia komórki NIEUDANE.
- [x] 4.4 `pick_winner`: konfiguracja z nieudanym seedem strojenia ma wynik −∞, ale jest kompletna; brak rekordu dalej daje `None`; wszystkie nieudane dają `None`. `cli.run_tune` przy `None` loguje ostrzeżenie odróżniające „niepełna siatka” od „brak udanej konfiguracji”. Weryfikacja: testy scenariuszy „Nieudana konfiguracja siatki” i „Cała siatka nieudana”.

## 5. Raport

- [x] 5.1 W `src/bif/reproduce/report.py` kolumna `n` pokazuje „u/N, f NaN”, gdy są nieudane seedy; średnia ± std tylko z udanych; status z `series_status`; legenda statusów opisuje NIEUDANE. Weryfikacja: test w `tests/test_reproduce_report.py` dla scenariusza „Komórka z nieudanymi seedami” (3 udane, 2 nieudane); `test_report_is_deterministic` przechodzi.
- [x] 5.2 Brak regresji raportu. Przed zmianami zapisać `docs/reproduction/bif-paper-results.md` jako punkt odniesienia. Po grupach 3–5 wyrenderować raport z obecnego `outputs/reproduction/results.jsonl` jednorazowym skryptem w scratchpadzie, który podmienia `VARIANTS["inst-pe"]` na starą wartość (bez `kl_term`). Weryfikacja: diff z punktem odniesienia pokazuje wyłącznie legendę statusów.

## 6. Przeliczenie i integracja

- [x] 6.1 Bramki: `uv run ruff check`, `uv run mypy`, `uv run pytest`, `uv run pre-commit run --all-files`. Weryfikacja: wszystkie przechodzą.
- [x] 6.2 Bit w bit dla skończonych przebiegów: przeliczyć z `--force --results <tmp>` seed 0 komórek `t1/xor/global`, `t1/xor/inst-samp` i `t1/orange_skin/inst-pe` przy `--threads-per-job 2`. Weryfikacja: wartości identyczne z rekordami tej samej pary (komórka, hash, seed) w `outputs/reproduction/results.jsonl`.
- [x] 6.3 `uv run bif-reproduce --cells table1 --jobs 2`, potem `uv run bif-reproduce --cells table1 --tune --jobs 2`, potem `uv run bif-reproduce --report`; na końcu `git checkout -- data/synthetic/nonlinear_additive/`. Weryfikacja: komórki inst-pe xor, nonlinear_additive i syn4–6 mają nowe wiersze bazowe na 5 seedach; wartości dla seedów pomierzonych w eksploracji zgadzają się z design.md (Syn3 seed 0 = 0.5780714285714286, xor/Syn4/Syn6 w przybliżeniu); żaden wiersz inst-pe nie ma już MCC −0.571, −0.180 ani 0.610 na wszystkich seedach.
- [x] 6.4 Uzupełnić `docs/reproduction/bif-paper-results.md` (regenerowany w 6.3) i README, jeśli opisują statusy raportu, o NIEUDANE. Weryfikacja: legenda w raporcie i README (jeśli dotyczy) wymienia NIEUDANE; `git diff` raportu pokazuje zmiany tylko w wierszach inst-pe, legendzie i nagłówku (commit, data).

## Workflow follow-up

- Zarchiwizować change (`/opsx:archive`) po przeglądzie; delta modyfikuje `paper-reproduction` i dodaje wymaganie do `paper-experiments`.
- Uwaga przy scalaniu z `optimize-reproduce-runtime`: oba zmieniają `src/bif/reproduce/runner.py` (różne funkcje).
