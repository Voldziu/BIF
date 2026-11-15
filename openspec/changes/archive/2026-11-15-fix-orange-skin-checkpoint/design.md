# Design

## Context

Motywacja: patrz proposal.md, sekcja Why. Stan kodu:

- `bif.run.checkpoints` (słownik dataset → ścieżka) jest używany tylko przez `compute_switches`, a przez nią przez `bif` i `bif-reproduce`. `featimp.main` (skrypt) i `train_network.test` (`bif-train --mode test`) szukają pliku przez `os.listdir(CHECKPOINTS_DIR)` z warunkiem „nazwa datasetu w nazwie pliku” i biorą ostatni pasujący. `train_network.test` dla porównań metod podmienia `adult_short` na `adult`.
- Rekord wyniku w `bif-reproduce` nie mówi, na którym modelu g policzono przebieg. `hp_hash` to skrót hiperparametrów, a klucz przebiegu to `(cell_id, hp_hash, seed, threads)`. Podmiana checkpointu nie unieważnia więc żadnego rekordu.
- `cli.run_tune` liczy zwycięzcę siatki na wszystkich seedach bez `--force` („seed 0 zwycięzcy jest użyty ponownie”). Dla Syn2 seedy 1–4 zwycięzcy już są w pliku, policzone na starym g.
- `report._fig2` uśrednia wszystkie rekordy z `dirichlet` dla hasha komórki global, a nie najnowszy rekord każdego seeda.

Weryfikacja z eksploracji: na zbiorze testowym wygenerowanym przez `get_data` (seed 0) checkpointy z mapy dają accuracy: xor 0.968, orange_skin `acc_1.00` 0.399 / `acc_0.96` 0.967, nonlinear_additive 0.979, syn4 0.654, syn5 0.676, syn6 0.738. Wszystkie poza `acc_1.00` mieszczą się w ±0.05 od nazwy pliku. `acc_1.00` na `orange_skin_mean5` daje 1.000 i zawsze przewiduje klasę 0.

## Goals / Non-Goals

**Goals:**
- Jeden, jawny model g na dataset we wszystkich wejściach kodu.
- Test, który wykrywa checkpoint niepasujący do danych.
- Wyniki w `results.jsonl` i raporcie wiedzą, na którym g powstały, a zmiana g przelicza dokładnie te komórki, których dotyczy.

**Non-Goals:**
- Usuwanie lub zmiana nazwy `..._acc_1.00.npy`.
- Mapa dla `adult` (porównania metod) i własnych checkpointów użytkownika. Zostaje dotychczasowe wyszukiwanie.
- Zmiana `hp_hash` lub klucza przebiegu dla wszystkich komórek.

## Decisions

**1. Moduł `bif.checkpoints` z mapą `G_CHECKPOINTS` (dataset → nazwa pliku) i funkcją ścieżki.**
`bif.run` importuje `featimp` i `train_network`, więc mapa nie może zostać w `bif.run`, jeśli tamte moduły mają z niej korzystać (import cykliczny). W mapie trzymamy nazwy plików, a nie pełne ścieżki: ścieżkę składa funkcja z `CHECKPOINTS_DIR`, a do rekordu trafia nazwa niezależna od maszyny. `bif.run.checkpoints` zostaje jako alias ścieżek (`{ds: str(path)}`), bo używają go testy i skrypty spike'ów.
Odrzucone: zmiana nazwy pliku `acc_1.00` na `orange_skin_mean5_...`. Rozwiązałaby `listdir`, ale zmienia artefakt autorów i nie chroni przed podobnym błędem w przyszłości. Test zgodności (decyzja 3) chroni.

**2. `featimp.main` i `train_network.test`: najpierw mapa, potem dotychczasowe wyszukiwanie.**
Gdy dataset jest w mapie, używamy go. W przeciwnym razie zostaje pętla po `listdir` bez zmian. `bif-train --mode test --dataset xor` przestaje zależeć od kolejności plików. Zachowanie dla `adult` i datasetów spoza mapy się nie zmienia.

**3. Test zgodności checkpointów z danymi.**
Dla każdego datasetu syntetycznego z mapy test generuje dane przez `get_data` (`build_args`, seed 0), ładuje model z mapy do `FC` i liczy accuracy na zbiorze testowym w trybie eval. Porównuje z liczbą z nazwy pliku (`acc_X.XX`, ±0.05). To szybki test bez treningu, ok. 1 s na dataset. Datasety rzeczywiste pomijamy, bo credit nie jest w repozytorium.

**4. `g_checkpoint` w rekordzie i filtr aktualności w `bif.reproduce`.**
`runner._record` dopisuje `g_checkpoint`: nazwę pliku z mapy dla komórek tabelarycznych i `None` dla MNIST (osobny klasyfikator). `store` dostaje funkcję `is_current(record)`. Rekord jest aktualny, gdy `record.get("g_checkpoint", LEGACY[dataset])` równa się bieżącej mapie. `LEGACY` to mapa sprzed zmiany: kopia bieżącej z orange_skin = `..._acc_1.00.npy`. MNIST i datasety spoza mapy są zawsze aktualne. Filtr stosują `done_keys` (wznawianie) i `read_records` przez nowy parametr `current_only` (domyślnie `True`), więc raport, `needs_tuning`, `pick_winner` i Rys. 2 widzą tylko aktualne rekordy. Plik pozostaje append-only; stare rekordy zostają jako historia.
Odrzucone: (a) `g_checkpoint` w hiperparametrach, bo zmienia `hp_hash` wszystkich komórek i wymusza przeliczenie całej macierzy; (b) `--force` dla Syn2 z wymuszeniem także przebiegów zwycięzcy, bo zmienia semantykę `--force` w `--tune` i wymaga pamiętania o ręcznym kroku; (c) ręczne usunięcie rekordów Syn2 z pliku, bo nieodtwarzalne i łamie append-only.

**5. Rys. 2: najnowszy rekord na seed.**
`_fig2` wybiera dla każdego seeda najnowszy aktualny rekord z `dirichlet`, tak jak `results._latest` robi to dla wartości. Wtedy `--force` nie dubluje seedów w średniej.

## Risks / Trade-offs

- [Mapa `LEGACY` jest zaszyta w kodzie] → to jednorazowy opis stanu sprzed zmiany, potrzebny tylko do interpretacji starych rekordów. Komentarz wskazuje ten change. Przy kolejnej podmianie modelu g nowe rekordy mają już pole, więc `LEGACY` się nie zmienia.
- [`read_records(current_only=True)` ukrywa rekordy w innych narzędziach] → domyślne ukrywanie jest zgodne z celem: raport i wznawianie nie mogą widzieć nieaktualnych wyników. Wywołania potrzebujące historii przekazują `current_only=False`.
- [Global Syn2 może dać inne wagi i Σσ, a teza z Rys. 2 może się odwrócić] → to zamierzony skutek. Raport pokaże nową wartość, a proposal wymienia Rys. 2 jako zmieniany.
- [Konflikt z `optimize-reproduce-runtime` w `runner.py`/`store.py`] → różne funkcje (`_record`, `done_keys` tutaj; harmonogram tam), scalenie mechaniczne.

## Migration Plan

1. Wdrożyć kod i testy; bramki ruff, mypy, pytest, pre-commit.
2. `uv run bif-reproduce --cells orange_skin --jobs 2`: liczy 3 komórki × 5 seedów, bo stare rekordy są nieaktualne. Potem `uv run bif-reproduce --cells orange_skin --tune --jobs 2` i `uv run bif-reproduce --report`.
3. Wycofanie: revert commita. Stare rekordy Syn2 znów są aktualne (brak pola, stara mapa), a nowe z polem `acc_0.96` nie pasują do starej mapy. Stary kod nie zna jednak filtra, więc po wycofaniu raport pomieszałby oba zestawy (najnowszy wygrywa). W razie wycofania przeliczyć Syn2 z `--force`.

## Weryfikacja zgodności wyników

- Referencja xor `bif --seed 0` bez zmian: `tests/reference_values.json`, M5 Pro 0.35008333333333336 przy 2 i 6 wątkach (`tests/test_smoke.py`, `tests/test_reproduce_runner.py::test_runner_matches_bif_reference`).
- Raport wygenerowany z obecnego `results.jsonl` po wdrożeniu, ale przed przeliczeniem, MUST różnić się od obecnego tylko wierszami Syn2 (BRAK, bo stare rekordy są nieaktualne) i sekcją Rys. 2 dla Syn2.
- Nowe wartości Syn2 porównać z eksploracją (seedy 0–4, 2 wątki, bazowe hiperparametry, `Darwin-arm64-Apple M5 Pro-torch2.14.1-threads2`): global 1.000 na każdym seedzie; inst-samp 0.017, 0.044, 0.061, 0.056, 0.042; inst-pe 0.562, 0.517, 0.599, 0.538, 0.563.
