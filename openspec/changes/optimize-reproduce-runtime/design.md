# Design

## Context

Motywacja: zob. proposal.md. Wymagania: zob. `specs/paper-reproduction/spec.md`.

Stan obecny (po `reproduce-paper-bif-results`):

- `runner.execute` ma pulę tabelaryczną (`--jobs`, domyślnie `cpu_count // threads` = 9) i pulę MNIST (`--mnist-jobs` = 2). Zadania trafiają do pul od razu, w kolejności grupowania. Procesy robocze żyją przez całą serię. Gdy proces padnie, jego grupy są ponawiane w nowej puli (do 3 rund).
- **Pamięć.**
  - W treningu z samplingiem `Model_switchlearning` i `Modelnn` przepuszczają przez fc1 → bn1 → fc2 → relu → bn2 → fc4 macierz `batch·S × cechy`, gdzie S = `num_Dir_samples`. Aktywacje warstw 200-neuronowych zapisane do backpropagacji zajmują `batch·S·200·4 B` każda.
  - Test (`test_get_switches`) liczy cały zbiór testowy naraz, czyli `n_test·S` wierszy. Przed tą zmianą robił to bez `torch.no_grad()`, więc autograd trzymał aktywacje g do końca przejścia, choć backward nie był wołany (zob. decyzja 7). Do tego przepuszczał te wiersze przez g, choć jego wyjście odrzucał, bo S powstaje przed g (zob. decyzja 8).
  - Przy point estimate wierszy jest tylko `batch`.
- **Zamrożenie g.** `featimp.train_switches` przy `--set_hooks 1` (domyślnie) rejestruje na wagach i biasach fc1, fc2 i fc4 hooki `grad * 0`. Autograd mimo to liczy gradient tych wag po wszystkich `batch·S` wierszach. Adam dostaje zerowe gradienty, więc parametry się nie zmieniają. BatchNorm (bn1, bn2) nie ma hooków i się uczy.
- **Zmierzone na M5 Pro, 24 GB.** Przy 9 procesach w strojeniu: 11 GB swapu, `kernel_task` ok. 280% CPU, 65% bezczynności, procesy w stanie „stuck”. Wcześniej `BrokenProcessPool` o 16:45.

### Pomiar szczytowej pamięci (zadanie 1.2)

Warunki: 2026-11-18, M5 Pro 24 GB, torch 2.14.1, 2 wątki na proces, kod z zamrożeniem g (zadanie 4.1), jeszcze bez `torch.no_grad()` w teście (zadanie 4.4; pomiar po nim w następnej sekcji).
- Każda komórka biegnie raz, z bazowymi hiperparametrami, w świeżym procesie. Seed 1000, żeby nazwy checkpointów nie kolidowały z seedami 0–4, których używają testy.
- Dwa procesy naraz (kolejka komórek z próbkowaniem i kolejka point estimate), jak przy `--jobs 2`.
- Skrypt pomiarowy odtwarza `run_spec`. Po każdej fazie zapisuje `ru_maxrss` i maksymalny fizyczny footprint procesu (`proc_pid_rusage`, `ri_lifetime_max_phys_footprint`), który liczy też strony skompresowane i wyswapowane.
- „Szczyt” to większa z tych dwóch wartości. MB = 2^20 B, GB = 2^30 B. Wiersze g to wiersze macierzy przepuszczanej przez fc1…fc4 w jednym kroku treningu (`batch·S`) i w teście (`n_test·S`).

| Komórka | S | wiersze g: trening | wiersze g: test | przed treningiem [MB] | po treningu [MB] | szczyt [MB] | `ru_maxrss` [MB] | footprint [MB] | czas [s] |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| t1/xor/global | 1 | 200 | 2 000 | 422 | 432 | 433 | 433 | 354 | 5 |
| t1/xor/inst-pe | 1 | 200 | 2 000 | 397 | 407 | 422 | 422 | 368 | 5 |
| t1/xor/inst-samp | 200 | 40 000 | 400 000 | 423 | 607 | 1 854 | 1 854 | 1 774 | 14 |
| t1/orange_skin/global | 1 | 200 | 2 000 | 423 | 433 | 434 | 434 | 355 | 5 |
| t1/orange_skin/inst-pe | 1 | 200 | 2 000 | 423 | 432 | 446 | 446 | 367 | 5 |
| t1/orange_skin/inst-samp | 200 | 40 000 | 400 000 | 422 | 606 | 1 853 | 1 853 | 1 773 | 23 |
| t1/nonlinear_additive/global | 1 | 1 000 | 2 000 | 423 | 436 | 437 | 437 | 358 | 5 |
| t1/nonlinear_additive/inst-pe | 1 | 1 000 | 2 000 | 423 | 440 | 447 | 447 | 368 | 5 |
| t1/nonlinear_additive/inst-samp | 1000 | 1 000 000 | 2 000 000 | 423 | 4 699 | 11 278 | 9 576 | 11 278 | 107 |
| t1/syn4/inst-pe | 1 | 500 | 2 000 | 423 | 436 | 449 | 449 | 370 | 5 |
| t1/syn4/inst-samp | 500 | 250 000 | 1 000 000 | 423 | 1 518 | 4 826 | 4 826 | 4 748 | 53 |
| t1/syn5/inst-pe | 1 | 500 | 2 000 | 422 | 436 | 448 | 448 | 369 | 5 |
| t1/syn5/inst-samp | 750 | 375 000 | 1 500 000 | 423 | 2 036 | 7 003 | 7 003 | 6 925 | 42 |
| t1/syn6/inst-pe | 1 | 1 000 | 2 000 | 422 | 440 | 448 | 448 | 369 | 5 |
| t1/syn6/inst-samp | 750 | 750 000 | 1 500 000 | 422 | 3 630 | 8 602 | 8 602 | 8 526 | 75 |
| t2/adult_short/global | 1 | 1 000 | 6 513 | 461 | 473 | 497 | 497 | 417 | 5 |
| t2/adult_short/local-paper-b1 | 1 | 1 000 | 6 513 | 461 | 476 | 524 | 524 | 445 | 5 |
| t2/adult_short/local-params | 500 | 500 000 | 3 256 500 | 460 | 2 645 | 13 064 | 7 255 | 13 064 | 92 |
| t2/credit/global | 1 | 1 000 | 667 | 749 | 749 | 749 | 749 | 605 | 5 |
| t2/credit/local-paper-b1 | 1 | 1 000 | 667 | 749 | 749 | 749 | 749 | 606 | 5 |
| t2/credit/local-params | 500 | 500 000 | 333 500 | 750 | 3 018 | 3 018 | 3 018 | 2 939 | 42 |
| t4/mnist/local | – | – | – | 420 | – | 658 | 658 | 579 | 8 |

Adult local-params i nonlinear_additive inst-samp zmierzono drugi raz, każdą w pojedynkę: bez drugiego procesu pomiarowego i bez testów innych zadań. Tabela podaje wynik tego pomiaru dla adult. W pierwszym, gdy obok biegły testy innych zadań, adult miał szczyt 11 420 MB. Nonlinear_additive dał oba razy ten sam wynik (11 278 i 11 271 MB).

Wnioski z pomiaru:
- `ru_maxrss` zaniża pomiar pod presją pamięci. Przy adult local-params pokazał 7 255 MB, a footprint 13 064 MB: system kompresował i swapował strony procesu. Pod większą presją (pierwszy pomiar) zaniżony był też footprint (11 420 MB), bo alokator wykorzystał ponownie strony zwolnione po treningu. Przy komórkach do 9 GB swap nie rósł i obie miary się zgadzają (RSS jest o ok. 80 MB wyższy przez biblioteki współdzielone).
- Adult local-params nawet w pojedynkę przekracza wolną pamięć tej maszyny. Inne aplikacje zajmują ok. 9 GB, a w czasie tego pomiaru swap urósł z 9,3 do 12,5 GB. Budżet tego nie naprawi: grupa adult i tak biegnie sama. `torch.no_grad()` w teście obniża ten szczyt do 10 997 MB (decyzja 7), a liczenie w teście samego S do 3 285 MB (decyzja 8; pomiary niżej).
- Szczyt przypada na test wszędzie poza credit, gdzie `n_test·S` = 333 500 < `batch·S` = 500 000. Pamięć zwolniona po treningu nie wraca do systemu przed testem (footprint po treningu nie spada), więc szczyt to w przybliżeniu suma części treningowej i testowej. Stąd suma w szacunku (decyzja 1).
- Stałe z komórek z próbkowaniem (aktywacja to 200 · 4 B na wiersz):
  - K_TRAIN = (po treningu − przed treningiem) / (`batch·S`·800 B) wynosi 5,5–6,05, przyjęte 6,1 (po pomiarze z zadania 4.5: 6,2);
  - K_TEST = (szczyt − po treningu) / (`n_test·S`·800 B) wynosi 4,09–4,34, przyjęte 4,4. Dla adult wynosi 4,19, a w pierwszym pomiarze pod większą presją 3,56. Po `torch.no_grad()` w teście K_TEST zmieniono na 3,4 (następna sekcja), a po liczeniu w teście samego S na 0,3 (zadanie 4.7);
  - BASE = 0,75 GB: maksimum „przed treningiem”, osiągnięte dla credit, bo pandas wczytuje CSV; dla pozostałych 0,40–0,46 GB;
  - MNIST: 658 MB, przyjęte 0,65 GB.
- Czas: point estimate ok. 5 s, głównie import torch; MNIST 8 s; komórki z próbkowaniem 14–107 s. Po odjęciu importu przepustowość wynosi 0,8–0,9 mln wierszy g/s przy 2 wątkach, więc koszt z decyzji 3 (wiersze) jest proporcjonalny do czasu.

### Pomiar po `torch.no_grad()` w teście (zadanie 4.5)

Warunki jak wyżej (seed 1000, 2 wątki, świeży proces na komórkę), ale tylko 8 komórek z próbkowaniem, po kolei, bez drugiego procesu pomiarowego. Komórek point estimate i MNIST nie mierzono ponownie: przy point estimate test ma tylko `n_test` wierszy, a MNIST nie używa `featimp`. „Przed” to wartości z tabeli wyżej.

| Komórka | wiersze g: test | szczyt [MB]: przed → po | K_TEST: przed → po |
|---|--:|--:|--:|
| t2/adult_short/local-params | 3 256 500 | 13 064 → 10 997 | 4,19 → 3,36 |
| t1/nonlinear_additive/inst-samp | 2 000 000 | 11 278 → 9 661 | 4,31 → 3,25 |
| t1/syn6/inst-samp | 1 500 000 | 8 602 → 7 394 | 4,34 → 3,29 |
| t1/syn5/inst-samp | 1 500 000 | 7 003 → 5 793 | 4,34 → 3,28 |
| t1/syn4/inst-samp | 1 000 000 | 4 826 → 4 012 | 4,34 → 3,28 |
| t2/credit/local-params | 333 500 | 3 018 → 3 019 | – → – (szczyt w treningu) |
| t1/orange_skin/inst-samp | 400 000 | 1 853 → 1 534 | 4,09 → 3,03 |
| t1/xor/inst-samp | 400 000 | 1 854 → 1 532 | 4,09 → 3,03 |

Wnioski z pomiaru:
- Metryki wszystkich 8 przebiegów są identyczne z pomiarem z zadania 1.2 (ten sam seed i liczba wątków).
- K_TEST wynosi 3,03–3,36, przyjęte 3,4 zamiast 4,4. Bez grafu przejście testowe trzyma naraz najwyżej 3 tensory aktywacji g (decyzja 7). Resztę stanowią tensory rozmiaru `n_test·S × cechy`: próbki Gamma, S i wejście g.
- Szczyt spada o 14–17% (przed pomiarem zakładaliśmy spadek kilkukrotny) i dalej przypada na test wszędzie poza credit. Czas prawie się nie zmienia (adult 92 → 89 s).
- K_TRAIN wynosi tym razem 5,60–6,10 (orange_skin 6,105). Trening się nie zmienił, a różnica wobec 6,05 to ok. 2 MB szumu pomiaru. Mimo to stała to maksimum pomiarów, więc K_TRAIN = 6,2 zamiast 6,1. BASE (maksimum 750 MB, credit) i MNIST bez zmian.
- Adult local-params: `ru_maxrss` 8 402 MB, footprint 10 997 MB, więc system dalej kompresował strony procesu, choć swap nie urósł (11,5 → 11,4 GB, zajęty po wcześniejszej serii).
- Szacunki grup z bazowymi hiperparametrami (budżet domyślny 16,8 GB): adult 16,4 → 13,6 GB, nonlinear_additive 14,2 → 12,5 GB, syn6 10,9 → 9,6 GB, syn5 8,8 → 7,5 GB, syn4 6,2 → 5,3 GB, credit 4,9 → 4,7 GB, xor i orange_skin 2,7 → 2,3 GB, MNIST 0,8 GB bez zmian. Grupa adult mieści się teraz w budżecie razem z grupą xor, orange_skin albo MNIST.

### Pomiar po liczeniu samego S w teście (zadanie 4.7)

Warunki jak w zadaniu 4.5: seed 1000, 2 wątki, 8 komórek z próbkowaniem po kolei, każda w świeżym procesie. Test liczy już samo S, bez warstw g (decyzja 8). „`no_grad`” to szczyt z poprzedniej tabeli. Kolumna „szczyt w” podaje fazę, w której padło maksimum, a przy teście także jego przyrost ponad szczyt po treningu.

| Komórka | szczyt [MB]: `no_grad` → bez g | szczyt w |
|---|--:|---|
| t2/adult_short/local-params | 10 997 → 3 285 | teście (+627 MB ponad trening) |
| t1/nonlinear_additive/inst-samp | 9 661 → 4 991 | teście (+297 MB ponad trening) |
| t1/syn6/inst-samp | 7 394 → 3 823 | teście (+191 MB ponad trening) |
| t1/syn5/inst-samp | 5 793 → 2 234 | teście (+197 MB ponad trening) |
| t1/syn4/inst-samp | 4 012 → 1 638 | teście (+130 MB ponad trening) |
| t2/credit/local-params | 3 019 → 3 020 | treningu |
| t1/orange_skin/inst-samp | 1 534 → 617 | teście (+9 MB ponad trening) |
| t1/xor/inst-samp | 1 532 → 617 | teście (+9 MB ponad trening) |

Wnioski z pomiaru:
- Metryki wszystkich 8 przebiegów są identyczne z pomiarem z zadania 4.5. Swap nie rósł (8,5 GB przez cały pomiar, zajęty po wcześniejszych seriach).
- Szczyt spada o 48–70%, np. adult local-params z 10 997 do 3 285 MB, a nonlinear_additive z 9 661 do 4 991 MB. Credit się nie zmienia, bo jego szczyt już wcześniej przypadał na trening. Czas spada o 0–3 s (adult 89 → 86 s).
- Poziom po treningu jest ten sam co wcześniej. Test podnosi szczyt jeszcze w 7 z 8 komórek, ale tylko o 9–627 MB, bo jego tensory nie trafiają w pamięć zwolnioną po treningu. W komórkach z dużym testem (adult, nonlinear_additive, syn4–6) przyrost to 3,0–3,6 tensora `n_test·S × d` floatów, gdzie d to liczba cech (14 dla adult, 11 dla danych syntetycznych). Dla adult to 627 MB przy tensorze 174 MB.
- K_TEST = (szczyt − po treningu) / (`n_test·S`·800 B) wynosi 0,17–0,26 (xor i orange_skin 0,03, credit 0), przyjęte 0,3 zamiast 3,4. Stała rośnie z d. Maksimum daje adult (d = 14), a credit (d = 29) stałej nie kalibruje, bo ma szczyt w treningu (Risks).
- K_TRAIN wynosi 5,60–6,06, a „przed treningiem” najwyżej 750 MB (credit), więc K_TRAIN = 6,2 i BASE = 0,75 GB zostają.
- Szacunek komórek z próbkowaniem przewyższa teraz zmierzony szczyt 1,28–1,60 raza (xor i orange_skin 2,0 raza, bo BASE pochodzi z credit).
- Szacunki grup z bazowymi hiperparametrami (budżet domyślny 16,8 GB): nonlinear_additive 12,5 → 7,0 GB, syn6 9,6 → 5,5 GB, adult 13,6 → 4,5 GB, credit 4,7 → 3,8 GB, syn5 7,5 → 3,4 GB, syn4 5,3 → 2,6 GB, xor i orange_skin 2,3 → 1,2 GB, MNIST 0,8 GB bez zmian. W budżecie mieszczą się naraz np. nonlinear_additive, adult, credit i xor (16,5 GB) albo dwie grupy nonlinear_additive i syn4 (16,5 GB). Trzy najcięższe (nonlinear_additive, syn6, adult) dają 17,0 GB, czyli 0,2 GB ponad budżet. Wcześniej grupa adult mieściła się tylko z xor, orange_skin albo MNIST.

### Pomiar efektu (zadanie 5.3)

Warunki:
- pełna macierz bazowa (110 przebiegów, 45 grup) z domyślnymi ustawieniami: `--jobs 9`, 2 wątki, budżet 16,8 GB;
- każda wersja kodu liczona do osobnego pliku wyników (`outputs/reproduction/results-runtime*.jsonl`), 2026-11-18/19, M5 Pro 24 GB;
- inne aplikacje zajmowały w tym czasie ok. 9–10 GB;
- „zapis do swapu” to przyrost licznika `Swapouts` z `vm_stat` w trakcie serii (strony po 16 KB). Samo „swap used” z `sysctl vm.swapusage` zostaje po wcześniejszych szczytach, więc nie mówi, czy seria swapowała.

| Wersja kodu | Czas ściany | Najwięcej grup naraz | Zapis do swapu w trakcie | Wartości vs `results.jsonl` |
|---|--:|--:|--:|---|
| przed zmianą (`--jobs 9` bez budżetu) | 75 min | 9 | nie mierzono; w strojeniu przy tych ustawieniach 11 GB swapu | – |
| budżet, LPT, świeży proces, zamrożenie g | 28,8 min | 3 | 5,0 GB | 190/190 identycznych |
| + `torch.no_grad()` w teście | 28,6 min | 4 | 0 | 190/190 identycznych |
| + samo S w teście (bez g) | 13,3 min | 7 | 0,9 GB (dwa krótkie skoki) | 190/190 identycznych |

Wnioski:
- Czas skrócił się 5,6 raza (75 → 13,3 min), a wartości metryk są bit w bit te same we wszystkich trzech seriach (skrypt porównujący każdą parę komórka, seed, k z `results.jsonl` nie zgłosił różnic).
- Sam budżet usunął zapychanie się systemu (jak w strojeniu: 11 GB swapu, `kernel_task` ok. 280% CPU). Grupy adult i nonlinear_additive musiały jednak iść pojedynczo, a każda grupa adult (13 GB) sama wypychała pamięć innych aplikacji na dysk.
- `torch.no_grad()` usunął swap, ale nie skrócił serii: szczyty spadły tylko o 14–17%, więc ciężkie grupy dalej szły prawie pojedynczo.
- Dopiero pominięcie g w teście zmniejszyło szczyty na tyle, że w budżecie mieści się do 7 grup naraz. Zapis do swapu (230 MB przy starcie 7 procesów i ok. 690 MB w połowie serii, gdy wolna pamięć spadła do 42%) wynika z tego, że inne aplikacje zajmowały ok. 40% RAM, a nie zakładane przez domyślne 70% ok. 30%. Mniejszy `--mem-budget` (np. 14) powinien go usunąć kosztem części równoległości.
- Symulacja harmonogramu na czasach z zadania 1.2 przewidziała 28,3 min dla pierwszej wersji (zmierzone 28,8) i ok. 12 min dla ostatniej (zmierzone 13,3). Dla 64 GB RAM ta sama symulacja daje ok. 5 min; granica CPU przy 9 procesach to ok. 4,5 min.

## Goals / Non-Goals

**Goals:**
- Brak swapowania przy domyślnych ustawieniach na 24 GB RAM.
- Krótszy czas ściany pełnej macierzy niż 75 minut.
- Wyniki bit w bit identyczne.

**Non-Goals:**
- Zmiany algorytmu, statystyk BatchNorm, liczby próbek lub wątków.
- Profilowanie i optymalizacja samego torch (alokator, MPS).
- Automatyczne dostrajanie `--jobs`. Użytkownik dalej je ustawia, a budżet pamięci jest dodatkowym ograniczeniem.

## Decisions

**1. Szacunek pamięci z kształtu obliczeń, skalibrowany pomiarem.**

`estimate_gb(group) = max(est(spec) for spec in group)`, bo przebiegi w grupie idą po kolei. Dla przebiegu tabelarycznego:

```
S        = num_Dir_samples, jeśli point_estimate == 0, inaczej 1
train    = batch * S                      (wiersze sieci g w kroku treningu)
test     = n_test(dataset) * S            (wiersze w test_get_switches)
est(GB)  = 1.2 * (BASE + (K_TRAIN * train + K_TEST * test) * 200 * 4 / 2**30)
```

- `n_test` to rozmiar zbioru testowego per dataset: stała tabela w kodzie, sprawdzana testem przez załadowanie danych.
- `BASE` (Python, torch i dane) oraz `K_TRAIN` i `K_TEST` (liczba tensorów rozmiaru aktywacji żyjących naraz) ustala się pomiarem z zadania 1.2: po jednym przebiegu na dataset i wariant, każdy w świeżym procesie (sekcja Context). Komórki z próbkowaniem zmierzono ponownie po `torch.no_grad()` w teście (zadanie 4.5, decyzja 7) i po liczeniu w teście samego S (zadanie 4.7, decyzja 8). Od decyzji 8 test nie ma aktywacji g, więc K_TEST to jego pamięć na wiersz w tych samych jednostkach (200 floatów). Wpisujemy maksymalne zaobserwowane wartości, zaokrąglone w górę: BASE = 0,75 GB, K_TRAIN = 6,2, K_TEST = 0,3 (przed `torch.no_grad()`: K_TRAIN = 6,1, K_TEST = 4,4; z `torch.no_grad()`, ale z g w teście: K_TEST = 3,4). Czynnik 1,2 to zapas 20%.
- MNIST ma stały szacunek z pomiaru: 1,2 · 0,65 GB.
- GB = 2^30 B, tak jak fizyczny RAM (24 GB to 24 · 2^30 B), więc budżet i szacunki są w tych samych jednostkach.

Odrzucona alternatywa: budżet bez szacunku (np. sztywne „max 3 ciężkie”). Jest prostszy, ale nie skaluje się z hiperparametrami strojenia: siatka zmienia `epochs`, a `batch` i `S` nie, więc szacunek z kształtu pozostaje trafny.

**2. Harmonogram: ręczne podawanie zadań do jednej puli.**

Każda grupa dostaje własny `ProcessPoolExecutor(max_workers=1, mp_context=spawn)`, zamykany po jej końcu. Pętla:
- bierze z kolejki (posortowanej malejąco wg kosztu, decyzja 3) pierwszą grupę, która mieści się w `budżet − suma(w toku)`, przy liczbie grup w toku < jobs oraz grupach MNIST w toku < `--mnist-jobs`;
- jeśli nic nie biegnie, a pierwsza grupa przekracza budżet, uruchamia ją samą i loguje ostrzeżenie;
- w przeciwnym razie czeka (`wait(FIRST_COMPLETED)`).

Ponawianie po `BrokenProcessPool` zostaje: grupa, której proces padł, wraca do kolejki (najwyżej 3 próby). Pozostałe grupy w toku tego nie odczuwają.

Odrzucone alternatywy:
- osobne pule dla „lekkich” i „ciężkich”: wymagają progu klasyfikacji i marnują budżet, gdy jedna pula stoi;
- semafor pamięci w workerach: worker nie zna stanu innych;
- jedna pula `ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1)` (pierwotny plan, odrzucony przy implementacji): CPython dopełnia taką pulę do `jobs` procesów, a bezczynne procesy trzymają zaimportowany torch (ok. 0,43 GB każdy) poza budżetem. Pomiar przy 3 grupach w toku i `--jobs 9` pokazał 3 bezczynne procesy obok 3 pracujących. Do tego śmierć jednego procesu psuje całą pulę i zużywa próbę każdej grupy w toku.

**3. Kolejność LPT.**

Koszt grupy to `Σ_spec (batch·S) · epochs · ceil(n_train / batch)`, czyli w przybliżeniu wiersze przetworzone w treningu, plus `n_test·S`. Sortujemy malejąco, a remisy rozstrzyga `cell_id` i seed, więc kolejność jest deterministyczna. Przy budżecie pamięci heurystyka „pierwsza pasująca” nadal preferuje najcięższe.

**4. Świeży proces na grupę i pomiar.**

Osobny proces na grupę (decyzja 2) zwalnia pamięć grupy po jej końcu i izoluje pomiar. Koszt to start procesu z importem torch, kilka sekund na grupę, czyli niewiele przy grupach trwających minuty.

Worker mierzy `time.perf_counter()` wokół grupy i `resource.getrusage(RUSAGE_SELF).ru_maxrss` na końcu (bajty na macOS, KiB na Linuksie, normalizowane do MB). Do każdego rekordu grupy dopisuje pola `group_seconds` i `group_max_rss_mb`. Nie wchodzą one do `run_key`, więc wznawianie działa bez zmian, a starsze rekordy bez tych pól są dalej czytelne.

Przy `--jobs 1` (w procesie głównym) RSS jest kumulatywny, więc zapisujemy `null`.

**5. Zamrożenie g przez `requires_grad_(False)`.**

W `train_switches` przy `args.set_hooks` zamiast hooków: `for p in (fc1, fc2, fc4).parameters(): p.requires_grad_(False)`, po `load_state_dict` i przed utworzeniem optymalizatora. Optymalizator dostaje te parametry jak dotąd (lista `model.parameters()` bez zmian). Ich `grad` pozostaje `None`, więc Adam je pomija.

Dlaczego to powinno być bit-identyczne:
- z hookami gradient wynosi dokładnie 0, więc momenty Adama są 0, a krok `lr·0/(0+eps)` = 0;
- gradienty pozostałych parametrów (sieć ważności, BN) i ich kolejność obliczeń w autogradzie się nie zmieniają, bo pominięty zostaje tylko składnik `dW` w backwardzie `addmm`, a nie `dX`;
- RNG nie jest dotykany.

Ryzyko: Adam z `foreach` grupuje parametry w listy. Inny skład listy nie zmienia arytmetyki per element, ale weryfikujemy to testem, a nie rozumowaniem.

Odrzucona alternatywa: `torch.no_grad()` dla g w treningu. Nie da się jej użyć, bo potrzebny jest gradient względem wejścia g (przez S). W teście gradient nie jest potrzebny (decyzja 7).

**6. Weryfikacja zgodności wyników.**
- Referencja xor `--seed 0` dla bieżącego odcisku środowiska (`tests/reference_values.json`, threads 2 i 6) MUST się zgadzać.
- Nowy test `tests/test_recompute_saved.py`, uruchamiany tylko przy `BIF_SLOW=1`, bo trwa kilkanaście minut. Z `outputs/reproduction/results.jsonl` wybiera po jednym rekordzie bazowym z seedem 0 dla każdego wariantu (global, inst-samp, inst-pe, local-params, local-paper-b1) z najtańszego datasetu oraz jeden rekord MNIST. Przelicza je przez `run_spec` z zapisaną liczbą wątków i porównuje wartości `==`. Bez pliku wyników test jest pomijany.
- Istniejący test `--jobs 1` == `--jobs 4` przechodzi przy nowym harmonogramie.

**7. `torch.no_grad()` w przejściu testowym.**

W `featimp.test_get_switches` samo przejście `model(inputs_test_samp, batch)` biegnie w `with torch.no_grad():`. `model.eval()` zostaje bez zmian.
- Test potrzebuje tylko S, a S służy wyłącznie do rankingu cech (`create_rank` przy MCC, `argsort` w `test_pruned`). Backward nie jest wołany, a pozostałe wyjścia modelu są odrzucane. Dalsze użycia S (`torch.mean(S, axis=2)`, `check_finite_switches`, `.detach().cpu().numpy()`) działają tak samo na tensorze bez `grad_fn`.
- Dlaczego wartości są te same: `no_grad` wyłącza tylko zapis grafu autogradu. Operacje i ich kernele się nie zmieniają (Linear, BatchNorm w trybie eval ze statystykami `running_*`, einsum, softplus). Próbkowanie Gamma (`rsample`) losuje tyle samo liczb w tej samej kolejności, więc stan RNG po teście też jest ten sam.
- Weryfikacja jak w decyzji 6: referencja xor `--seed 0` (6 i 2 wątki) i przeliczenie 6 z 6 zapisanych przebiegów (`BIF_SLOW=1`). Dodatkowo S z kodu sprzed zmiany i po niej porównano przez `torch.equal` przy tym samym checkpoincie i seedzie (xor inst-samp i inst-pe, credit local-params i local-paper-b1, 2 i 6 wątków): S, wejścia i stan RNG są identyczne. Metryki ponownego pomiaru pamięci (seed 1000) są też równe metrykom pomiaru z zadania 1.2 we wszystkich 8 komórkach z próbkowaniem.
- Efekt: bez grafu żyją naraz najwyżej 3 tensory aktywacji (wyjście bn1 oraz wyjście fc2 i jego relu) zamiast 4 zapisanych do backwardu (wyjścia fc1, bn1, relu i bn2). K_TEST spada z 4,4 do 3,4, a szczyty komórek z próbkowaniem o 14–17%, np. adult local-params z 13 064 do 10 997 MB (Context). Spadek jest umiarkowany, bo także bez grafu przejście w przód materializuje aktywacje g, tylko nie trzyma ich do końca. Same aktywacje g usuwa z testu decyzja 8.

**8. W teście samo S, bez warstw g.**

Wyliczenie S przeniesiono bez zmian z `Model_switchlearning.forward` do nowej metody `importance(x)`, która zwraca `(phi, S, pre_phi)`. To sieć ważności (phi_fc1 … phi_fc3, softplus), a przy samplingu także próbki Gamma, razem z martwą gałęzią `compute_loop`. `forward` woła `importance`, a potem liczy g jak dotąd, więc trening się nie zmienia. `featimp.test_get_switches` woła dla `Model_switchlearning` samo `importance`, dalej pod `torch.no_grad()` i po `model.eval()`. `Modelnn` (global) zostaje przy pełnym `forward`, bo `run.compute_switches` i `featimp.main` wołają test tylko przy `switch_nn`.
- Dlaczego wartości są te same: S powstaje w całości przed g, z tych samych operacji w tej samej kolejności. g nie losuje, a w trybie eval BatchNorm g normalizuje statystykami `running_*` i ich nie zmienia. Wyjście g (`_outputs`) test odrzucał, a model jest lokalny w `test_get_switches`. Stan RNG po teście jest więc ten sam.
- Weryfikacja jak w decyzji 7: `tests/test_smoke.py` (6 z 6; xor `--seed 0` przy 6 wątkach daje MCC 0.35008333333333336), `test_runner_matches_bif_reference` (2 wątki) i przeliczenie 6 z 6 zapisanych przebiegów (`BIF_SLOW=1`).
  - `torch.equal` przy tym samym checkpoincie i seedzie (xor inst-samp i inst-pe, credit local-params i local-paper-b1, 2 i 6 wątków) porównał trzy wersje testu: z papera (z autogradem), z `torch.no_grad()` i nową. S, wejścia, ground truth i stan RNG są identyczne.
  - Dwa kroki Adama modelu sprzed podziału i po nim (tryb train, g zamrożone jak w `train_switches`) dają identyczne wyjścia, phi, S, pre_phi, stratę, gradienty, `state_dict` i stan RNG.
  - Metryki ponownego pomiaru pamięci (seed 1000) są równe metrykom pomiaru z zadania 4.5 we wszystkich 8 komórkach z próbkowaniem.
- Efekt: test nie alokuje aktywacji g (`n_test·S × 200` floatów, dla adult 2,4 GB każda). Trzyma tylko tensory `n_test·S × d` (d ≤ 29 cech): jedynki parametru rate, próbki Gamma, S i maski walidacji parametrów `Gamma`. Szczyty komórek z próbkowaniem spadają o 48–70% (poza credit, który ma szczyt w treningu), np. adult local-params z 10 997 do 3 285 MB. Szczyt to teraz w przybliżeniu trening plus 3,0–3,6 tensora `n_test·S × d`, a K_TEST spada z 3,4 do 0,3 (Context).

## Risks / Trade-offs

- [Szacunek pamięci za niski, więc dalej swap] → kalibracja na pomiarach z 20% zapasu. Pola `group_max_rss_mb` pozwalają po serii porównać szacunek z rzeczywistością, a raport ostrzega, gdy pomiar przekroczy szacunek.
- [Szacunek za wysoki, więc niewykorzystane rdzenie] → domyślny budżet 70% RAM, regulowany `--mem-budget`.
- [Zamrożenie zmienia bity (np. inny kernel Adama)] → test przeliczenia zapisanych przebiegów. Przy różnicy wycofujemy zamrożenie (zostaje hook), a resztę zmiany zostawiamy.
- [`torch.no_grad()` w teście zmienia bity] → te same sprawdzenia (decyzja 7). Przy różnicy wycofujemy tylko `no_grad` i wracamy do K_TEST = 4,4.
- [Samo S w teście zmienia bity] → te same sprawdzenia (decyzja 8). Przy różnicy wycofujemy tylko pominięcie g i wracamy do K_TEST = 3,4.
- [K_TEST za niski dla danych z wieloma cechami: pamięć testu rośnie z d, a stałą skalibrowano na adult (d = 14)] → credit (d = 29) ma szczyt w treningu: przyrost w teście (ok. 3,5 · 37 MB) mieści się w ok. 195 MB, o które footprint po treningu jest niższy od szczytu. Szacunek sumuje część treningową i testową, a trening dominuje (credit: szacunek 3,8 GB przy szczycie 2,9 GB).
- [Świeży proces wydłuża krótkie grupy (xor, kilka sekund)] → narzut startu kilka sekund na grupę, akceptowalny. Pomiar `group_seconds` pokaże, czy grupy xor warto łączyć w przyszłości.
- [Zmiany w `featimp.train_switches`, `featimp.test_get_switches` i `Model_switchlearning` dotyczą też samego `bif`] → to zamierzone. Bramką jest referencja xor.

## Migration Plan

Zmiana wstecznie zgodna:
- nowe pola w JSONL są opcjonalne;
- domyślne `--jobs` bez zmian, dochodzi tylko budżet;
- wyniki identyczne, więc trwającej ani zakończonej serii nie trzeba liczyć od nowa.

Wycofanie: revert commitów. Zapisane wyniki zostają ważne.

## Open Questions

- Czy łączyć bardzo krótkie grupy (xor) w większe zadania, żeby zmniejszyć narzut świeżego procesu? Decyzja po pomiarze `group_seconds`. Nie zmienia ona speca.
