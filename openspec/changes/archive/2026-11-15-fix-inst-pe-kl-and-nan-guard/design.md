# Design

## Context

Motywacja: patrz proposal.md, sekcja Why. Stan kodu, który kształtuje rozwiązanie:

- `bif.reproduce.cells.VARIANTS["inst-pe"] = {"switch_nn": 1, "point_estimate": 1}`, więc `kl_term` pochodzi z wpisu datasetu w `params.yml`. `hp_hash` to skrót pełnego słownika hiperparametrów (`store.hp_hash`), więc dodanie `kl_term=0` zmienia hash tam, gdzie `params.yml` ma `kl_term: 1` (xor, nonlinear_additive, syn4, syn5, syn6). Dla orange_skin hash się nie zmienia.
- `bif.run.compute_switches` zwraca `Switches` z S: lokalne (`test_get_switches`, przy samplingu uśrednione po próbkach) albo globalne (z pliku rankingu). `evaluate` liczy z niego MCC (`test_pruned_syn`) albo accuracy (`test_pruned`). Po drodze nic nie sprawdza skończoności S.
- `evaluation_metrics.create_rank` sortuje przez `np.argsort(score)[::-1]`. NaN trafia na koniec rosnącego porządku, czyli na początek rankingu, i każda instancja z NaN „wybiera” ostatnie indeksy cech.
- Runner: `run_spec` daje rekordy, `run_group` łapie wyjątki jako błędy bez rekordu, a `pending` pomija przebiegi, których klucz `(cell_id, hp_hash, seed, threads)` jest w pliku. `results.series` rzutuje `value` na `float`. `pick_winner` zwraca `None`, gdy którakolwiek konfiguracja siatki nie ma wyniku na seedzie 0.

## Goals / Non-Goals

**Goals:**
- Przebieg z nieskończonym S nie daje żadnej liczby wyglądającej na wynik, ani w `bif`, ani w `bif-reproduce`.
- Nieudany przebieg jest trwałym, wznawialnym wynikiem: nie jest liczony ponownie, nie blokuje strojenia, jest widoczny w raporcie.
- Dla przebiegów ze skończonym S wartości są bit w bit takie same jak przed zmianą.

**Non-Goals:**
- Zmiana kodu z papera, który produkuje NaN (`featimp.loss_function`, `train_switches`, `create_rank`). Tylko wpis do REFACTOR_PROBLEMS.md.
- Strażnik w skrypcie `featimp.py` (`__main__`) i w `train_network.test`. To osobne wejścia, `bif-reproduce` ich nie używa.
- Wykrywanie degeneracji innych niż NaN/inf (np. S ~1e-21 na credit B.1).

## Decisions

**1. `kl_term=0` w `VARIANTS["inst-pe"]`, a nie w `params.yml`.**
`params.yml` to plik z kodu papera, czytany też przez `bif` z linii poleceń. Zmiana tam zmieniłaby domyślne zachowanie `bif` dla xor i innych datasetów oraz referencję xor. Wariant w `bif-reproduce` to jedyne miejsce, które definiuje, co znaczy „inst-pe” w porównaniu z paperem. Wariant `local-paper-b1` już robi to samo dla adult i credit.
Odrzucone: osobne wpisy inst-pe w `params.yml`. Mieszają hiperparametry autorów z naszą interpretacją B.1.

**2. Sprawdzenie skończoności w `bif.run.compute_switches`, nowy wyjątek `NonFiniteSwitchesError(RuntimeError)` w `bif.run`.**
Sprawdzane jest S zwracane w `Switches`, po uśrednieniu próbek przy samplingu, dla obu gałęzi (lokalnej i globalnej). To jedno wspólne miejsce dla `bif` (`run_once`) i `bif-reproduce` (`run_multi_k`), a przy tym przed jakąkolwiek metryką. `torch.isfinite` nie zużywa RNG i nie zmienia S, więc skończone przebiegi są nietknięte. Komunikat podaje dataset, liczbę nieskończonych elementów i kształt S.
`bif.run.main` łapie wyjątek, loguje błąd i kończy się kodem 1. Seria `--runs_num` przerywa się na tym seedzie: wcześniejsze seedy są zalogowane, podsumowania serii nie ma.
Odrzucone: (a) strażnik w `create_rank`/`binary_classification_metrics`, bo to kod ewaluacji papera, używany też przez `train_network`, i nie obejmuje ścieżki accuracy; (b) strażnik tylko w runnerze, bo `bif` dalej logowałby fałszywe MCC; (c) łamanie remisów przez permutację w `create_rank`, bo NaN dałby wtedy losowe MCC ≈ 0, czyli nadal liczbę udającą wynik.

**3. Rekord nieudanego przebiegu w runnerze.**
`run_spec` łapie wyłącznie `NonFiniteSwitchesError` i zwraca rekordy tego samego kształtu co udane: jeden na każde k komórki (`cell.k_values`), z `value: null`, `failure: "nonfinite_switches"` i `failure_detail` (tekst wyjątku). Bez podsumowania Dirichleta. Inne wyjątki dalej trafiają do `GroupResult.errors` bez rekordu.
Ponieważ klucz przebiegu jest ten sam, `pending`/`done_keys` pomija nieudany przebieg bez zmian w `store`, a `--force` liczy go ponownie. Rekord na każde k zachowuje zasadę „przebieg jest w pliku w całości albo wcale”.
Odrzucone: `value: NaN` w JSON. Python by to zapisał, ale to niestandardowy JSON, a `float(NaN)` po cichu wpadałby do średnich.

**4. Odczyt: seria plus zbiór nieudanych seedów.**
`results.series` dla `(cell, hash, threads)` bierze najnowszy rekord każdej pary (k, seed), tak jak dotąd. Rekord z `value: null` oznacza nieudany seed. Seria wartości (`Series`) zawiera tylko udane seedy. Obok powstaje mapa k → zbiór nieudanych seedów. Ponowne przeliczenie z `--force` z wynikiem skończonym zastępuje porażkę, i odwrotnie (wygrywa najnowszy znacznik czasu).
Status: `criterion.Status` dostaje `"NIEUDANE"`. `series_status` zwraca NIEUDANE, gdy którykolwiek z wymaganych seedów jest nieudany. W przeciwnym razie działa dotychczasowa logika (ZGODNE/LEPSZE/ROZNICA/BRAK). `needs_tuning` traktuje NIEUDANE jak ROZNICA.

**5. Wybór zwycięzcy siatki.**
W `pick_winner` konfiguracja z nieudanym seedem strojenia (dla któregokolwiek k) jest kompletna z wynikiem −∞. Konfiguracja bez żadnego rekordu dalej daje `None` (niepełna siatka). Jeśli wszystkie konfiguracje są nieudane, wynik to `None`, a `cli.run_tune` loguje, że nie ma udanej konfiguracji siatki. Remisy rozstrzyga kolejność siatki, jak dotąd.

**6. Raport.**
W kolumnie `n` pojawia się „u/N, f NaN”, gdy są nieudane seedy. Średnia ± std liczona jest tylko z udanych, a status zgodnie z decyzją 4. Legenda statusów w nagłówku raportu dostaje opis NIEUDANE.

## Risks / Trade-offs

- [`kl_term=0` może nadal dawać NaN na niektórych komórkach, np. gdy wszystkie φ wiersza spadną do 0 i S = 0/0] → status NIEUDANE pokaże to jawnie w raporcie. To pożądany efekt zmiany, nie ryzyko dla poprawności.
- [Stare rekordy inst-pe w `results.jsonl` z innym `hp_hash`] → raport ich nie używa (szuka hasha bieżącej konfiguracji). Zostają jako historia i nie są usuwane.
- [Zmiana kształtu odczytu wyników może przypadkiem zmienić statusy istniejących komórek] → test: raport wygenerowany z obecnego `results.jsonl` przed i po zmianie musi być identyczny poza wierszami inst-pe, które dostają nowe hashe, i legendą.
- [Konflikt z aktywnym `optimize-reproduce-runtime` w `runner.py`] → zmiany dotyczą innych funkcji (`run_spec` tutaj, harmonogram i `train_switches` tam). Ten change da się wdrożyć niezależnie, a scalenie jest mechaniczne.
- [`bif --runs_num N` przerywa serię na pierwszym NaN] → akceptowalne, bo seria z fałszywą wartością jest gorsza niż przerwana. Komunikat mówi, który seed zawiódł.

## Migration Plan

1. Wdrożyć kod i testy. Bramki: ruff, mypy strict, pytest, pre-commit.
2. `uv run bif-reproduce --cells table1 --jobs 2` liczy nowe hashe inst-pe (5 komórek × 5 seedów; pe jest lekkie). Potem `--tune`: siatka dla komórek ROZNICA/NIEUDANE na seedzie 0, zwycięzca na seedach 0–4. Potem `--report`. Po serii: `git checkout -- data/synthetic/nonlinear_additive/`.
3. Wycofanie: revert commita. Rekordy nowych hashy w `results.jsonl` są wtedy ignorowane przez raport, a rekordy nieudane czyta tylko nowy kod. Plik wyników nie wymaga migracji.

## Weryfikacja zgodności wyników

- Referencja xor `bif --seed 0` (wariant inst-samp z `params.yml`) MUST zostać bez zmian: `tests/reference_values.json`, na MacBooku M5 Pro 0.35008333333333336 przy 2 i 6 wątkach. Sprawdzają to `tests/test_smoke.py` i `tests/test_reproduce_runner.py::test_runner_matches_bif_reference`.
- Przebiegi ze skończonym S są bit w bit takie same: przeliczyć z `--force` do osobnego pliku wyników (`--results`) jeden seed (0) komórek xor global, xor inst-samp i orange_skin inst-pe przy 2 wątkach i porównać wartości z istniejącymi rekordami w `outputs/reproduction/results.jsonl` (ta sama para komórka/hash/seed).
- Nowe wartości inst-pe porównać z pomiarem z eksploracji (środowisko `Darwin-arm64-Apple M5 Pro-torch2.14.1-threads2`, bazowe hiperparametry, `kl_term=0`): Syn3 seed 0 = 0.5780714285714286; xor seedy 0–4 ≈ 0.195, 0.891, 0.635, 0.520, 0.840; Syn4 ≈ 0.70, 0.63, 0.68, 0.50, 0.72; Syn6 seedy 0–2 ≈ 0.845, 0.841, 0.792. Rozbieżność oznacza błąd wdrożenia, nie nową fizykę.
- Strażnik: Syn3 inst-pe z `kl_term=1` kończy się błędem nieskończonych przełączników (kod wyjścia 1) zamiast MCC −0.571. Komenda: `uv run bif --load_params 0 --dataset nonlinear_additive --switch_nn 1 --point_estimate 1 --kl_term 1 --alpha 0.1 --batch 1000 --epochs 10 --lr 0.05 --seed 0`. `--load_params 0` jest potrzebne, bo przy wczytywaniu `params.yml` jego wpis nadpisuje flagi z linii poleceń.
