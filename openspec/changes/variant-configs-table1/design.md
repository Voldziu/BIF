# Design

## Context

Motywacja: zob. proposal.md (Why). Wymagania: `specs/paper-reproduction/spec.md`.

Stan obecny:
- **Bazowe hiperparametry.** Komórki Tab. 1 biorą je z `params.yml` przez `cells.base_hparams`. Wariant różni się tylko przełącznikami (`cells.VARIANTS`): inst-samp ma `kl_term` z `params.yml`, czyli 1, a inst-pe ma 0.
- **Strojenie `--tune`.** Komórki ROZNICA/NIEUDANE stroi siatka lr × alpha × epochs (`results.GRID_*`). Wybiera na seedzie 0 zbioru testowego (wynik optymistyczny, oznaczony w raporcie). Batch i `num_Dir_samples` są wspólne dla obu wariantów.
- **Podział danych.** `train_network.get_data` dzieli dane syntetyczne 80/20 permutacją z ustalonym ziarnem numpy. Seed przebiegu zmienia tylko torch. Zbiór testowy (2000 przykładów) jest więc taki sam we wszystkich przebiegach.
- **Sampling.** `Model_switchlearning.importance` losuje Gamma(φ, 1) z walidacją argumentów (domyślną w obecnym torch). Bez KL φ potrafi spaść do 0 i przebieg przerywa się błędem. Suma próbek równa 0 kończy przebieg `assert`em.
- **Ewaluacja.** `bif.run.evaluate` liczy MCC z S na zbiorze testowym. Dla każdej instancji wybiera tyle cech, ile ma prawdziwych (`evaluation_metrics.binary_classification_metrics`, gałęzie xor/orange/nonlinear/syn).
- **Siatki autorów z 2020** (historia gita, usunięte w 2023 w `23f4af2`):
  - `parameters.txt` z `df5400d` (folder wyników `sampling_nokl`): lr {0.1, 0.01} × epochs {5, 10, 20, 50} × num_Dir_samples {20, 50, 100} dla 6 datasetów, batch domyślny 110;
  - `parameters.txt` z `1cd3d71` (folder `point_nokl`): lr {0.01, 0.05, 0.1} × epochs {3, 5, 10, 20, 50} × batch {10, 50, 110, 200} dla Syn3–6.

## Goals / Non-Goals

**Goals:**
- Porównać pe i samp, gdy każdy ma swoją konfigurację wybraną bez dotykania zbioru testowego.
- Pokazać w raporcie mechanizm wycieku etykiety.
- Zachować bit w bit wszystkie istniejące wyniki.

**Non-Goals:**
- Zmiana wyników bazowych i `--tune`; zmiana danych (10 cech w Syn1–3) i modeli g.
- Strojenie Tab. 2.
- Zmiana kryterium zgodności.
- Poprawianie funkcji celu, żeby usunąć wyciek. To byłaby zmiana metody, nie reprodukcja.

## Decisions

**1. Podział walidacyjny przez flagę w hiperparametrach.**
- Klucz `split` w hiperparametrach przebiegu (`"val"`). `build_args` przekazuje go do `args`, a `get_data` po zwykłym podziale 80/20 zastępuje zbiór testowy ostatnimi 20% części treningowej i trenuje na pierwszych 80%: 6400 / 1600 przykładów dla danych syntetycznych, z odpowiadającymi im `datatypes`.
- Reszta potoku (trening, `test_get_switches`, MCC) działa bez zmian na podmienionych zbiorach.
- Bez klucza `split` kod idzie dotychczasową ścieżką.
- Klucz zmienia `hp_hash`, więc przebiegi walidacyjne i testowe tej samej konfiguracji mają różne klucze wznowienia.

Odrzucone alternatywy:
- walidacja krzyżowa: 5 razy więcej obliczeń, a siatka ma ok. 1000 przebiegów;
- osobny zbiór wygenerowany innym ziarnem: zmienia generator danych i rozkład;
- wybór na seedzie 0 testu: to już robi `--tune` i daje wynik optymistyczny.

**2. Siatki autorów, osobno dla każdego wariantu, bez KL.**
- samp: lr {0.1, 0.01} × epochs {5, 10, 20, 50} × num_Dir_samples {20, 50, 100}, batch 110, czyli 24 konfiguracje;
- pe: lr {0.01, 0.05, 0.1} × epochs {3, 5, 10, 20, 50} × batch {10, 50, 110, 200}, czyli 60 konfiguracji;
- obie z `kl_term=0`, a `alpha` z `params.yml` (bez KL nie ma wpływu, ale trzyma `hp_hash` stabilnym).

Uzasadnienie: to jedyne zachowane ślady, jak autorzy stroili każdy wariant (foldery `sampling_nokl` i `point_nokl`). Siatka pe obejmuje też xor i orange_skin, których autorzy w tym pliku nie mieli: ta sama siatka dla każdego datasetu jest prostsza i nie faworyzuje żadnego.

Odrzucona alternatywa: obecna siatka `--tune` (lr × alpha × epochs). Bez KL alpha nic nie zmienia, a batch i liczba próbek, które dla pe i samp okazały się kluczowe, są w niej stałe.

**3. Wybór: średnie MCC z seedów 0 i 1 na walidacji, potem seedy 0–4 na teście.**
- Remis rozstrzyga kolejność siatki.
- Konfiguracja nieudana (NaN) na którymś z dwóch seedów przegrywa.
- Zwycięzca jest liczony bez `split`, na pełnym zbiorze treningowym (8000), ze źródłem `val`. Etap 2 ma więc tę samą ilość danych co przebiegi bazowe.
- Etapy liczy `bif-reproduce --tune-val [--cells ...]` przez ten sam harmonogram (`execute`).
- Przebiegi wyboru mają źródło `val-grid` i nie trafiają do tabel.

Uzasadnienie dwóch seedów: przy wyborze na jednym seedzie zaobserwowaliśmy „przekleństwo zwycięzcy”. Syn3 samp: 0.885 na seedzie 0, 0.525 na pięciu. Trzy seedy wydłużyłyby obliczenia o połowę.

**4. Zabezpieczenie φ → 0: Gamma bez walidacji argumentów i maskowanie zer.**
- W `Model_switchlearning.importance` (funkcja `dirichlet_switches`) Gamma powstaje z `validate_args=False`.
- Pierwotne założenie, że Gamma(0) daje 0 i S = 0/0 = NaN, okazało się fałszywe na torch 2.14 (CPU). Bez walidacji torch obcina każdą próbkę do `finfo(float32).tiny`, także dla koncentracji 0 i NaN. Suma próbek nigdy nie jest więc 0, a zapadnięta sieć dałaby jednostajne S i „ważny” MCC.
- Dlatego, gdy nie wszystkie φ są dodatnie, próbki tych cech zastępuje `φ.detach()`. Gamma(0) daje wtedy 0, NaN zostaje NaN, a instancja bez dodatniego φ ma S = NaN. Taki przebieg kończy się `check_finite_switches` → `NonFiniteSwitchesError` → rekord nieudany (NIEUDANE).
- Gdy wszystkie φ > 0, kod idzie dosłownie dawną ścieżką. Test porównuje S i gradient z dawnym kodem (bit w bit).
- Konsekwencja: φ = 0 w trakcie treningu daje nieskończony gradient próbki, a więc NaN w wagach i przebieg nieudany. Przebiegi samp bez KL, które dojdą do φ = 0, przegrywają przy wyborze (decyzja 3).
- `Modelnn.forward` (global z samplingiem, nieużywany przez komórki) dostaje tylko `validate_args=False`.

Odrzucone alternatywy:
- obcięcie φ ≥ ε: zmieniłoby wartości przebiegów z bardzo małym, ale dodatnim φ;
- liczenie Gamma na „bezpiecznej” koncentracji (np. 1 zamiast 0), żeby gradient był skończony: przebieg by przetrwał, ale numerycznie różniłby się od kodu autorów;
- globalne `set_default_validate_args(False)`: dotyka też innych rozkładów.

**5. Wskaźnik wycieku liczony w runnerze z S zbioru testowego.**
- `run_spec` dla komórek lokalnych Tab. 1 woła `compute_switches` i `evaluate` bezpośrednio zamiast `run_multi_k`; wartości są te same, bo ewaluacja nie zużywa RNG wpływającego na wynik.
- Z `sw.S`, etykiet `sw.ytst` i prawdziwych cech liczy `leak` i `leak_truth`:
  - S po uśrednieniu próbek; prawdziwe cechy z tych samych definicji co MCC;
  - wybór k cech o największej ważności przez `np.argsort`, bez losowej permutacji `create_rank`, więc bez zużycia RNG; k jak w MCC.
- Wartości trafiają do rekordu jako zwykłe pola, poza kluczem wznowienia.
- Funkcja liczenia wycieku jest w osobnym, testowalnym module `bif.reproduce`.

Odrzucona alternatywa: osobny skrypt analityczny poza rekordami. Raport potrzebuje wycieku dla każdego przebiegu, a bazowe komórki i tak trzeba przeliczyć.

**6. Raport.**
- W Tab. 1 komórki inst-samp i inst-pe dostają wiersz `val` pod wierszem bazowym, tak jak wiersz `--tune` (średnia ± std, status, konfiguracja). Tab. 1 dostaje też ostatnią kolumnę z wyciekiem (średnie `leak`/`leak_truth` każdego wiersza). Istniejące kolumny zostają bez zmian.
- Bilans dostaje linię „Tab. 1 lokalne, strojenie na walidacji: X/12”.
- Rekordy `val` są wyszukiwane po `hp_hash` zwycięzcy (jak kolumna `--tune`). Jeśli zwycięzca ma te same hiperparametry co przebieg z innego źródła, raport użyje tych samych, identycznych liczb.

**7. Przeliczenie bazowych komórek lokalnych dla wycieku.** `bif-reproduce --cells t1/<ds>/inst --force` dla Syn1–6 (55 przebiegów, kilka minut) dopisuje rekordy z polami wycieku. Raport bierze najnowsze rekordy, a wartości metryk muszą być identyczne z poprzednimi (weryfikacja poniżej).

**8. Jak weryfikujemy zgodność wyników.**
- **Referencja xor `--seed 0`** z `tests/reference_values.json`: MCC 0.35008333333333336 przy 6 i 2 wątkach, odcisk `Darwin-arm64-Apple M5 Pro-torch2.14.1-threads{6,2}`. Sprawdzają ją `tests/test_smoke.py` i `test_runner_matches_bif_reference`, które obejmują zmiany w `importance`, `get_data` i `run_spec`.
- **`BIF_SLOW=1 tests/test_recompute_saved.py`**: 6 zapisanych przebiegów bazowych seeda 0 (xor global/inst-samp/inst-pe, credit local-params/local-paper-b1, MNIST) liczonych od nowa musi dać wartości `==` zapisanym.
- **Przeliczenie 55 bazowych przebiegów lokalnych** (decyzja 7): skrypt porównujący nowe rekordy z `results.jsonl` dla każdej pary (komórka, seed, k) musi zgłosić 0 różnic.
- **Nowe ścieżki** (podział walidacyjny, φ = 0, wyciek) mają własne testy jednostkowe. Nie mają wartości referencyjnej z papera.

## Risks / Trade-offs

- [Walidacja ma 1600 przykładów, więc wybór jest zaszumiony] → średnia z 2 seedów; wynik końcowy na teście z 5 seedów.
- [Zwycięzca na krawędzi siatki, np. pe przy lr 0.1, jak sugeruje eksploracja] → raport pokazuje konfigurację. Rozszerzenie siatki to osobna decyzja, bo siatka ma pochodzić od autorów.
- [samp bez KL często kończy się NaN] → przebiegi nieudane przegrywają przy wyborze. Jeśli cała siatka komórki jest nieudana, komórka nie ma wyniku `val` (status BRAK i ostrzeżenie w logu, jak w `--tune`).
- [Syn1–3 dalej mają 11 cech zamiast 10, a szerokość sieci ważności wynosi 200 zamiast 20] → wyniki `val` mogą dalej odbiegać od papera; opisane w REFACTOR_PROBLEMS.md, poza zakresem.
- [Wyciek dla Syn4–6, gdzie zbiór prawdziwych cech zależy od cechy wybierającej, a nie od klasy] → `leak_truth` pokazuje, ile różnicy między klasami ma sama prawda.
- [Ok. 1000 przebiegów walidacyjnych to ok. godzina] → harmonogram z budżetem pamięci, wznawianie; konfiguracje mają małe S (≤ 100) i małe batche, więc mieszczą się szeroko.
- [Zmiany w `get_data`, `importance` i `run_spec` dotyczą też `bif`] → bramką są referencja xor i przeliczenie zapisanych przebiegów.

## Migration Plan

Zmiana wstecznie zgodna:
- nowe pola rekordów są opcjonalne (starsze rekordy bez `leak` raport pokazuje jako „–”);
- domyślne działanie `bif-reproduce` bez `--tune-val` jest bez zmian.

Wycofanie: revert commitów. Rekordy `val` i `val-grid` w pliku wyników nie przeszkadzają staremu raportowi, bo pomija on nieznane źródła.

## Open Questions

- Czy prosić autorów o pliki z konfiguracjami użytymi w Tab. 1? Nie blokuje tej zmiany. Odpowiedź może tylko potwierdzić albo zastąpić wybór na walidacji.
