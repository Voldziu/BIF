# Design

## Context

Motywacja i zakres: zob. proposal.md. Wymagania: zob. `specs/paper-reproduction/spec.md`.

Stan kodu, który kształtuje podejście:

- `bif.run.get_args()` czyta `sys.argv`. Przy `--load_params 1` nadpisuje wszystkie pola wartościami z `params.yml`, także `switch_nn` i `point_estimate`. `run_once(args)` trenuje przełączniki, wyznacza `S` i testuje jedno `k` (`ktop_real`), po czym zwraca metrykę.
- `test_pruned` (dane rzeczywiste) nie zużywa RNG. RNG zużywa wyznaczanie `S` w `test_get_switches`, bo przy samplingu losuje próbki Dirichleta. Ewaluacja wielu `k` na jednym `S` daje więc dla każdego `k` ten sam wynik co osobny przebieg z tym `k`.
- Checkpoint przełączników lokalnych (`switches_<ds>_batch_..._samp_<n>[_seed_N].pt`) nie zawiera w nazwie `point_estimate` ani `kl_term`. Warianty inst-samp i inst-pe tego samego datasetu i seeda zapisują się do tego samego pliku.
- Globalny model przełączników zapisuje `state_dict` w `outputs/checkpoints_bif/`. Pierwszy parametr po `softplus` to koncentracje Dirichleta (`phi_est` w `train_switches`), z których wynika średnia i wariancja wag.
- `bif-mnist` tylko loguje `accuracies: [...]` i nic nie zwraca. `--seed` jest pojedynczy (domyślnie 5).
- Każdy przebieg `nonlinear_additive` nadpisuje śledzony plik `data/synthetic/nonlinear_additive/dataset_nonlinear_additive.npy` (opisane w REFACTOR_PROBLEMS.md).
- Na CPU przebieg credit trwa ok. 47 s. Paper dla Syn1 podaje MCC 1.0, a xor `--seed 0` daje około 0.35.
- Wynik zależy od maszyny i liczby wątków torch. Na M5 Pro xor `--seed 0` daje 0.350083 przy 2 i 6 wątkach (6 to domyślna wartość torch), 0.354972 przy 1, 0.353444 przy 4, 0.353139 przy 8 i 12 oraz 0.350389 przy 10. Referencja 0.3476388888888889 z testu powstała na innej maszynie i tu nie przechodzi, także na niezmienionym kodzie.

## Goals / Non-Goals

**Goals:**
- Jedno polecenie liczy, wznawia i raportuje całą macierz.
- Wyniki są bit w bit zgodne z `bif`/`bif-mnist` przy tym samym seedzie i tych samych hiperparametrach.
- Raport jasno odróżnia wyniki bazowe od strojonych.

**Non-Goals:**
- Obliczenia na GPU (CUDA/MPS). Modele są małe, a zysk niepewny. Wyniki z GPU nie byłyby zgodne bit w bit z referencją CPU, a `bif` na danych tabelarycznych nie obsługuje urządzeń. Przyspieszenie daje równoległość procesów na CPU (decyzja 10).
- Naprawa błędów kodu z papera znalezionych w trakcie (trafiają do REFACTOR_PROBLEMS.md).
- Wykresy: raport ma postać tabel markdown, a Rys. 2 jest opisany liczbami.

## Decisions

**1. Wywołania w procesie zamiast subprocess `bif`.**
`bif-reproduce` woła funkcje `bif.run` bezpośrednio. Daje to dostęp do `S` (wiele k na jednym treningu) i do zwracanej metryki bez parsowania logów, a do tego oszczędza czas importu torch.
Odrzucona alternatywa: subprocess per przebieg, jak w `experiments/feature_hyperparam.py`. Ma lepszą izolację stanu, ale wymaga parsowania logów i ponownego treningu dla każdego k.
Seedowanie przez `set_seed(seed)` na początku każdego przebiegu daje ten sam stan RNG co świeży proces.

**2. Minimalny refaktor `bif.run`.**
- `build_args(overrides: dict, load_params: bool) -> Namespace` buduje argumenty z parsera bez `sys.argv`. `get_args()` korzysta z niego i działa jak dotąd.
- `run_once` dzieli się na dwie funkcje: `compute_switches(args)` (dane, model g, trening przełączników, wyznaczenie `S`) i `evaluate(args, ..., ktop)`. `run_once` składa je jak dotąd dla `ktop_real`. Nowa funkcja `run_multi_k(args, ktops)` ewaluuje listę k na jednym `S`.
- Kolejność operacji i zużycie RNG przed wyznaczeniem `S` się nie zmieniają, a CSV w `outputs/results/` dostaje wiersz dla każdego k.

**3. Definicje wariantów.**
Wariant to nadpisanie przełączników na bazowym wpisie datasetu z `params.yml`:

| wariant | switch_nn | point_estimate | kl_term |
|---|---|---|---|
| global (Syn1–3) | 0 | 1 | 0 |
| inst-samp | 1 | 0 | 1 |
| inst-pe | 1 | 1 | wartość bazowa |
| real `params` (local) | wartości z `params.yml` | | |
| real `paper-b1` (local) | 1 | 1 | 0 |
| real global | 0 | 1 | 0 |

Global = point estimate bez KL. Tak jest we wpisie `orange_skin` w `params.yml` (jedyny wpis global) i w Appendix A.1 („analytic mean… proved to work faster and better”). Tab. 3 mówi wprawdzie „gl, samp”, ale tylko z tą konfiguracją globalną autorzy coś zostawili.

**4. Seedy i MNIST.**
Tabelaryczne komórki liczą seedy 0..4, tak samo jak `bif --runs_num 5`. MNIST również 0..4, przez `do_featimp_exp`, który po zmianie zwraca listę dokładności (logowanie bez zmian). Domyślny `--seed 5` w `bif-mnist` zostaje. Paper nie podaje seedów, więc wartości liczbowe nie muszą się pokryć z zakomentowanymi wynikami S1–S5 w `switch_mnist_featimp.py`.

**5. Format wyników.**
Wyniki trafiają do `outputs/reproduction/results.jsonl`, jeden przebieg na linię: `cell_id`, `variant`, `k`, `seed`, `metric`, `value`, `hparams` (komplet), `hp_source` (`base`/`tuned`), `threads`, `env` (odcisk środowiska), `timestamp`, `git_commit`. Kluczem wznowienia jest (`cell_id`, hash `hparams`, `seed`, `threads`).
Odrzucona alternatywa: rozszerzenie istniejącego CSV. Nie ma nagłówka i ma ustalony układ kolumn, na którym polega spec `reproducibility`.

**6. Referencje papera.**
Plik `src/bif/reproduce/paper_reference.yml` przechowuje wartości ze skali papera przeliczone na ułamki: Tab. 1 i 2 (w %) dzielone przez 100, σ z Tab. 3 (MCC) bez zmian, σ z Tab. 5 (w %) dzielone przez 100. Gdy σ brak, zapisujemy `null`, a próg minimalny pozostaje jedyną tolerancją. W Tab. 2 dla adult local k=5 paper podaje „82,3”, co czytamy jako 0.823. Każdy wpis ma pole `source`, np. `"Tab.1 Syn3 BIF (inst, samp)"`.

**7. Grid strojenia.**
Siatka: lr ∈ {0.001, 0.01, 0.05} × alpha ∈ {0.01, 0.1, 1} × epochs ∈ {5, 10}, czyli 18 konfiguracji. Batch i num_Dir_samples są bazowe. Liczona na seedzie 0, a wybór następuje według metryki komórki. Dla Tab. 2 kryterium to średnia accuracy po k ∈ {1,3,5}, bo przełączniki są wspólne. Zwycięzca idzie na seedy 0..4.
Raport podaje, że strojenie odbywało się na zbiorze testowym (kod nie ma zbioru walidacyjnego), więc wynik „po strojeniu” jest optymistyczny.

**8. Rys. 2 / Appendix C.**
Po każdym przebiegu global Syn1–3 runner czyta `state_dict` z `outputs/checkpoints_bif/` i liczy `phi = softplus(param0)`. Następnie wyznacza średnią `m = phi/Σphi` i wariancję `m(1−m)/(Σphi+1)`, a w JSONL zapisuje `m`, `σ` i `Σσ`. Funkcje treningowe zostają nietknięte.

**9. Raport.**
`--report` czyta JSONL i renderuje `docs/reproduction/bif-paper-results.md`:
- nagłówek z commitem, datą i liczbą seedów;
- tabele w układzie Tab. 1, 2 i 4 papera z wierszami wariantów;
- tabelę strojenia;
- sekcję Rys. 2;
- legendę statusów.

Raport jest deterministyczny dla danego JSONL, więc ponowne generowanie nie tworzy zbędnych różnic w diffie.

**10. Równoległość: `--jobs N` na procesach CPU.**
Docelowa maszyna to MacBook z Apple M5 Pro (18 rdzeni, 24 GB RAM, bez CUDA).
- **Mechanizm.** `concurrent.futures.ProcessPoolExecutor` z kontekstem `spawn` (domyślny na macOS, ten sam na Linuksie). Funkcja robocza jest na poziomie modułu i dostaje tylko serializowalny opis zadania.
- **Wątki.** Każdy przebieg, także przy `--jobs 1`, wykonuje się z `torch.set_num_threads(--threads-per-job)`, domyślnie 2. Liczba wątków zmienia wynik, więc musi być stała dla całej serii i trafia do każdego rekordu JSONL. Wybór 2: na M5 Pro daje ten sam wynik co domyślne 6 wątków `bif` (xor seed 0 = 0.350083) i pozwala uruchomić około 8 procesów na 18 rdzeniach. Zgodność z samodzielnym `bif` wymaga uruchomienia go z tą samą liczbą wątków (`OMP_NUM_THREADS`).
- **Jednostka pracy (kolejka).** Wszystkie przebiegi danego (dataset, seed) tworzą jedno zadanie i wykonują się po kolei w jednym workerze: inst-samp, inst-pe, global, a dla danych rzeczywistych `params`, `paper-b1` i global. Grupowanie usuwa kolizję nazw checkpointów (warianty lokalne dzielą plik). Przy strojeniu kluczem grupy jest (dataset, konfiguracja hiperparametrów, seed), bo komórki inst-samp i inst-pe tego samego datasetu z tą samą konfiguracją też dzielą plik. Liczba zadań: Tab. 1 to 30, Tab. 2 to 10, MNIST to 5.
- **Zapis wyników.** Workery zwracają rekordy, a do `results.jsonl` dopisuje wyłącznie proces główny, po każdym zakończonym zadaniu. Przerwanie traci więc tylko zadania w toku.
- **MNIST.** Proces główny pobiera MNIST przed startem puli, żeby uniknąć równoległego pobierania do `data/MNIST/`. Zadania MNIST mają osobny limit `--mnist-jobs`, domyślnie 2, bo są cięższe pamięciowo.
- **Domyślne `--jobs`.** `max(1, os.cpu_count() // threads_per_job)`, czyli 9 na M5 Pro przy 2 wątkach. Część rdzeni to rdzenie energooszczędne, a uruchamianie bez blokady uśpienia na baterii jest wolne. README zaleca `caffeinate -i uv run bif-reproduce ...` przy zasilaniu.
- **Postęp.** Proces główny loguje „zadanie i/n gotowe”, oszacowanie pozostałego czasu i błędy zadań. Błąd jednego zadania nie przerywa pozostałych, jest logowany z identyfikatorem i trafia do podsumowania na końcu.

Odrzucone alternatywy:
- **Wątki.** GIL i stan globalny torch/numpy, w tym `set_seed`, wykluczają je.
- **Osobne procesy `bif` przez subprocess.** Wada jak w decyzji 1.
- **Pojedynczy przebieg, w którym torch używa wszystkich wątków.** Małe tensory nie skalują się na 18 rdzeni.

**11. Referencja per maszyna.**
Plik `tests/reference_values.json` mapuje odcisk środowiska na MCC dla xor z `--seed 0`. Odcisk to `system-arch-procesor-torch<wersja>-threads<n>`; procesor to `sysctl machdep.cpu.brand_string` na macOS, `model name` z `/proc/cpuinfo` na Linuksie, a w innych przypadkach `platform.processor()`.
- Test referencji odczytuje wartość dla bieżącego odcisku. Gdy jej brak, `pytest.skip` z instrukcją: `BIF_RECORD_REFERENCE=1 uv run pytest tests/test_smoke.py::test_xor_seed0_mcc`.
- Przy tej zmiennej test dopisuje nowy wpis i nie nadpisuje istniejących.
- Wartość 0.3476388888888889 zostaje w pliku jako wpis historyczny z adnotacją. Wpis dla M5 Pro (0.35008333333333336) został zweryfikowany na niezmienionym kodzie (`git stash`) przed refaktorem.
- `test_runs_num_loops_over_seeds` porównuje z tą samą referencją.

Odrzucone alternatywy:
- `xfail` poza maszyną autora: brak automatycznej kontroli niezmienności wyników.
- Tolerancja zamiast równości: nie wykryłaby drobnej zmiany kolejności RNG.

**Weryfikacja zgodności wyników:**
- Smoke test `tests/test_smoke.py::test_xor_seed0_mcc` porównuje z referencją dla bieżącego odcisku środowiska (decyzja 11) i MUST przechodzić po refaktorze `bif.run`. Na M5 Pro wynik przed i po refaktorze to 0.35008333333333336.
- Nowy test: `run_multi_k` dla `adult_short`, seed 0, k = [3] daje tę samą accuracy co `run_once` z `ktop_real=3` i tym samym seedem. Adult jest w repo, więc test nie zależy od credit.
- Nowy test: komórka xor inst-samp przez runner, seed 0, z `--threads-per-job` równym liczbie wątków referencji, daje wartość referencyjną. Runner niczego więc nie zmienia względem `bif`.
- Testy jednostkowe kryterium dla scenariuszy ze speca (σ = 0, ROZNICA, LEPSZE, σ = null).
- MNIST: `bif-mnist --seed 5` loguje te same `accuracies` przed zmianą i po niej (test istniejący, pomijany bez `data/MNIST/raw`).
- Równoległość: ten sam mały zestaw (xor i orange_skin, wszystkie warianty, seedy 0–1) z `--jobs 1` i `--jobs 4` przy tym samym `--threads-per-job` daje identyczne wartości w JSONL.

## Risks / Trade-offs

- [Kolizja nazw checkpointów inst-samp/inst-pe] → runner trenuje i ewaluuje wariant w jednym wywołaniu, przed kolejnym wariantem, więc kolizja nie wpływa na wynik. Problem trafia do REFACTOR_PROBLEMS.md bez zmiany nazw, bo zmiana nazw dotyczy spec `reproducibility`.
- [Stan globalny torch/numpy między przebiegami w jednym procesie] → `set_seed` przed każdym przebiegiem, a test równości z `bif` (xor seed 0) to wykrywa.
- [xor bazowo daje 0.35 zamiast 1.0, więc wiele komórek może mieć status ROZNICA] → to oczekiwany wynik do opisania w pracy. Strojenie jest jawnie oznaczone, a wynik bazowy zostaje w raporcie.
- [Strojenie na zbiorze testowym zawyża wynik] → oznaczenie „po strojeniu” i uwaga w raporcie. Wybór z 18 konfiguracji na 1 seedzie, raportowanie na 5.
- [Interpretacja „global = pe” może być niezgodna z Tab. 3 („gl, samp”)] → decyzja zapisana w raporcie. Wariant global-samp można dodać jako kolejny wiersz bez zmiany architektury.
- [Długi czas obliczeń, kilka godzin CPU sekwencyjnie] → `--jobs` (decyzja 10), wznawianie z JSONL i filtr `--cells` (tabela, dataset lub id komórki).
- [Nadpisywanie śledzonego `dataset_nonlinear_additive.npy`, przy `--jobs` także równolegle z kilku procesów] → przez błąd ze zbłąkanym apostrofem `get_data` nigdy tego pliku nie czyta, tylko generuje dane od nowa (stały seed numpy) i zapisuje. Wyścig zapisów może najwyżej uszkodzić śledzony plik, nie wyniki. README przypomina o `git checkout -- data/synthetic/nonlinear_additive/`, a wpis w REFACTOR_PROBLEMS.md opisuje wyścig.
- [Liczba wątków zmienia wynik (potwierdzone: 0.350–0.355 dla xor)] → stała `--threads-per-job` dla całej serii, zapisana w rekordach. Raport podaje liczbę wątków, a seria liczona inną liczbą wątków nie jest mieszana z bieżącą, bo liczba wątków wchodzi do klucza wznowienia.
- [Inne maszyny dadzą inne liczby niż ten MacBook] → raport podaje odcisk środowiska. Porównanie z paperem jest i tak tolerancyjne (2σ), więc różnice rzędu 0.005 MCC nie zmieniają statusów.
- [Równoległe dopisywanie do CSV `outputs/results/` i `outputs/logs/bif.log`] → krótkie dopisy w trybie append na lokalnym dysku nie przeplatają się w praktyce. Raport opiera się wyłącznie na JSONL zapisywanym przez proces główny, więc CSV i log są tylko pomocnicze.
- [Pamięć: 9 workerów z torch, około 0.5 GB każdy, plus MNIST] → osobny limit `--mnist-jobs` i 24 GB RAM dają zapas. Przy błędach pamięci wystarczy zmniejszyć `--jobs`.
- [Credit z OpenML zamiast Kaggle] → zbiór jest ten sam (284807 / 492, te same kolumny). Różnice mogą się pojawić tylko na poziomie formatu liczb w CSV.

## Migration Plan

Zmiana addytywna: nowa komenda i nowe pliki. Wycofanie to usunięcie `src/bif/reproduce/`, wpisu w `pyproject.toml` i raportu. Refaktor `bif.run` i `bif-mnist` zachowuje zachowanie CLI.

## Open Questions

- Czy raport ma dodatkowo zawierać wykres słupkowy z Rys. 2? Można go dodać później bez zmiany formatu danych.
