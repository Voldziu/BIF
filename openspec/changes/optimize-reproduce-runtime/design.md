# Design

## Context

Motywacja: zob. proposal.md. Wymagania: zob. `specs/paper-reproduction/spec.md`.

Stan obecny (po `reproduce-paper-bif-results`):

- `runner.execute` ma pulę tabelaryczną (`--jobs`, domyślnie `cpu_count // threads` = 9) i pulę MNIST (`--mnist-jobs` = 2). Zadania trafiają do pul od razu, w kolejności grupowania. Procesy robocze żyją przez całą serię. Gdy proces padnie, jego grupy są ponawiane w nowej puli (do 3 rund).
- **Pamięć.**
  - W treningu z samplingiem `Model_switchlearning` i `Modelnn` przepuszczają przez fc1 → bn1 → fc2 → relu → bn2 → fc4 macierz `batch·S × cechy`, gdzie S = `num_Dir_samples`. Aktywacje warstw 200-neuronowych zapisane do backpropagacji zajmują `batch·S·200·4 B` każda.
  - Test (`test_get_switches`) liczy cały zbiór testowy naraz, czyli `n_test·S` wierszy, choć bez gradientów.
  - Przy point estimate wierszy jest tylko `batch`.
- **Zamrożenie g.** `featimp.train_switches` przy `--set_hooks 1` (domyślnie) rejestruje na wagach i biasach fc1, fc2 i fc4 hooki `grad * 0`. Autograd mimo to liczy gradient tych wag po wszystkich `batch·S` wierszach. Adam dostaje zerowe gradienty, więc parametry się nie zmieniają. BatchNorm (bn1, bn2) nie ma hooków i się uczy.
- **Zmierzone na M5 Pro, 24 GB.** Przy 9 procesach w strojeniu: 11 GB swapu, `kernel_task` ok. 280% CPU, 65% bezczynności, procesy w stanie „stuck”. Wcześniej `BrokenProcessPool` o 16:45. Szczytowego RSS pojedynczych grup jeszcze nie zmierzono: pomiar przerwano, żeby nie spowalniać strojenia.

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
est(GB)  = BASE + (K_TRAIN * train + K_TEST * test) * 200 * 4 / 1e9
```

- `n_test` to rozmiar zbioru testowego per dataset: stała tabela w kodzie, sprawdzana testem przez załadowanie danych.
- `BASE` (Python, torch i dane) oraz `K_TRAIN` i `K_TEST` (liczba tensorów rozmiaru aktywacji żyjących naraz) ustala się pomiarem z zadania 1.x. Pomiar robimy na `--jobs 1`, po jednym przebiegu na dataset i wariant. Wpisujemy maksymalne zaobserwowane wartości z zapasem 20%.
- MNIST ma stały szacunek z pomiaru.

Odrzucona alternatywa: budżet bez szacunku (np. sztywne „max 3 ciężkie”). Jest prostszy, ale nie skaluje się z hiperparametrami strojenia: siatka zmienia `epochs`, a `batch` i `S` nie, więc szacunek z kształtu pozostaje trafny.

**2. Harmonogram: ręczne podawanie zadań do jednej puli.**

Jedna `ProcessPoolExecutor(max_workers=jobs, mp_context=spawn, max_tasks_per_child=1)`. Pętla:
- bierze z kolejki (posortowanej malejąco wg kosztu, decyzja 3) pierwszą grupę, która mieści się w `budżet − suma(w toku)`, przy liczbie grup w toku < jobs oraz grupach MNIST w toku < `--mnist-jobs`;
- jeśli nic nie biegnie, a pierwsza grupa przekracza budżet, uruchamia ją samą i loguje ostrzeżenie;
- w przeciwnym razie czeka (`wait(FIRST_COMPLETED)`).

Ponawianie po `BrokenProcessPool` zostaje: nowa pula, te same zasady.

Odrzucone alternatywy:
- osobne pule dla „lekkich” i „ciężkich”: wymagają progu klasyfikacji i marnują budżet, gdy jedna pula stoi;
- semafor pamięci w workerach: worker nie zna stanu innych.

**3. Kolejność LPT.**

Koszt grupy to `Σ_spec (batch·S) · epochs · ceil(n_train / batch)`, czyli w przybliżeniu wiersze przetworzone w treningu, plus `n_test·S`. Sortujemy malejąco, a remisy rozstrzyga `cell_id` i seed, więc kolejność jest deterministyczna. Przy budżecie pamięci heurystyka „pierwsza pasująca” nadal preferuje najcięższe.

**4. Świeży proces na grupę i pomiar.**

`max_tasks_per_child=1` (Python ≥ 3.11) zwalnia pamięć grupy po jej końcu i izoluje pomiar. Koszt to start procesu z importem torch, kilka sekund na grupę, czyli niewiele przy grupach trwających minuty.

Worker mierzy `time.perf_counter()` wokół grupy i `resource.getrusage(RUSAGE_SELF).ru_maxrss` na końcu (bajty na macOS, KiB na Linuksie, normalizowane do MB). Do każdego rekordu grupy dopisuje pola `group_seconds` i `group_max_rss_mb`. Nie wchodzą one do `run_key`, więc wznawianie działa bez zmian, a starsze rekordy bez tych pól są dalej czytelne.

Przy `--jobs 1` (w procesie głównym) RSS jest kumulatywny, więc zapisujemy `null`.

**5. Zamrożenie g przez `requires_grad_(False)`.**

W `train_switches` przy `args.set_hooks` zamiast hooków: `for p in (fc1, fc2, fc4).parameters(): p.requires_grad_(False)`, po `load_state_dict` i przed utworzeniem optymalizatora. Optymalizator dostaje te parametry jak dotąd (lista `model.parameters()` bez zmian). Ich `grad` pozostaje `None`, więc Adam je pomija.

Dlaczego to powinno być bit-identyczne:
- z hookami gradient wynosi dokładnie 0, więc momenty Adama są 0, a krok `lr·0/(0+eps)` = 0;
- gradienty pozostałych parametrów (sieć ważności, BN) i ich kolejność obliczeń w autogradzie się nie zmieniają, bo pominięty zostaje tylko składnik `dW` w backwardzie `addmm`, a nie `dX`;
- RNG nie jest dotykany.

Ryzyko: Adam z `foreach` grupuje parametry w listy. Inny skład listy nie zmienia arytmetyki per element, ale weryfikujemy to testem, a nie rozumowaniem.

Odrzucona alternatywa: `torch.no_grad()` dla g. Nie da się jej użyć, bo potrzebny jest gradient względem wejścia g (przez S).

**6. Weryfikacja zgodności wyników.**
- Referencja xor `--seed 0` dla bieżącego odcisku środowiska (`tests/reference_values.json`, threads 2 i 6) MUST się zgadzać.
- Nowy test `tests/test_recompute_saved.py`, uruchamiany tylko przy `BIF_SLOW=1`, bo trwa kilkanaście minut. Z `outputs/reproduction/results.jsonl` wybiera po jednym rekordzie bazowym z seedem 0 dla każdego wariantu (global, inst-samp, inst-pe, local-params, local-paper-b1) z najtańszego datasetu oraz jeden rekord MNIST. Przelicza je przez `run_spec` z zapisaną liczbą wątków i porównuje wartości `==`. Bez pliku wyników test jest pomijany.
- Istniejący test `--jobs 1` == `--jobs 4` przechodzi przy nowym harmonogramie.

## Risks / Trade-offs

- [Szacunek pamięci za niski, więc dalej swap] → kalibracja na pomiarach z 20% zapasu. Pola `group_max_rss_mb` pozwalają po serii porównać szacunek z rzeczywistością, a raport ostrzega, gdy pomiar przekroczy szacunek.
- [Szacunek za wysoki, więc niewykorzystane rdzenie] → domyślny budżet 70% RAM, regulowany `--mem-budget`.
- [Zamrożenie zmienia bity (np. inny kernel Adama)] → test przeliczenia zapisanych przebiegów. Przy różnicy wycofujemy zamrożenie (zostaje hook), a resztę zmiany zostawiamy.
- [`max_tasks_per_child` wydłuża krótkie grupy (xor, kilka sekund)] → narzut startu kilka sekund na grupę, akceptowalny. Pomiar `group_seconds` pokaże, czy grupy xor warto łączyć w przyszłości.
- [Zmiana w `featimp.train_switches` dotyczy też samego `bif`] → to zamierzone. Bramką jest referencja xor.

## Migration Plan

Zmiana wstecznie zgodna:
- nowe pola w JSONL są opcjonalne;
- domyślne `--jobs` bez zmian, dochodzi tylko budżet;
- wyniki identyczne, więc trwającej ani zakończonej serii nie trzeba liczyć od nowa.

Wycofanie: revert commitów. Zapisane wyniki zostają ważne.

## Open Questions

- Czy łączyć bardzo krótkie grupy (xor) w większe zadania, żeby zmniejszyć narzut świeżego procesu? Decyzja po pomiarze `group_seconds`. Nie zmienia ona speca.
