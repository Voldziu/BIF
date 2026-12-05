# Tasks

## 1. Sampling bez KL: zabezpieczenie φ → 0

- [x] 1.1 W `Model_switchlearning.importance` i `Modelnn.forward` tworzyć Gamma z `validate_args=False` i usunąć `assert` przy sumie próbek równej 0 (instancja z samymi zerami daje S = NaN). Weryfikacja:
  - test jednostkowy: φ z zerem dla jednej cechy nie rzuca wyjątku i daje skończone S, a φ z samymi zerami dla instancji daje NaN w jej wierszu S;
  - `uv run pytest tests/test_smoke.py tests/test_reproduce_runner.py::test_runner_matches_bif_reference` (referencja xor przy 6 i 2 wątkach) przechodzi;
  - `BIF_SLOW=1 uv run pytest tests/test_recompute_saved.py` przechodzi 6/6.
- [x] 1.2 Test w `tests/test_reproduce_runner.py`: przebieg inst-samp, którego przełączniki staną się NaN (podmieniona sieć ważności zwracająca φ = 0), zapisuje rekord nieudany (`nonfinite_switches`), a seria liczy dalej. Weryfikacja: test przechodzi.
- [x] 1.3 Wpis w REFACTOR_PROBLEMS.md: torch 1.4 autorów nie walidował argumentów Gamma, a obecny torch przerywa samp bez KL przy φ = 0; opisać zabezpieczenie. Weryfikacja: wpis istnieje.

## 2. Podział walidacyjny

- [x] 2.1 Klucz `split: "val"` w hiperparametrach przebiegu (przez `build_args`) sprawia, że `get_data` trenuje na pierwszych 80% części treningowej, a metrykę liczy na ostatnich 20%, z odpowiadającymi im `datatypes`. Bez klucza ścieżka zostaje bez zmian. Weryfikacja:
  - test: dla xor i syn4 rozmiary 6400 / 1600, zbiór walidacyjny jest podzbiorem części treningowej i nie ma wspólnych wierszy ze zbiorem testowym;
  - referencja xor (`tests/test_smoke.py`) przechodzi.

## 3. Strojenie wariantów na walidacji (`--tune-val`)

- [x] 3.1 W `bif/reproduce/results.py` dodać siatki wariantów i wybór zwycięzcy (design.md, decyzje 2–3):
  - siatka samp: 24 konfiguracje (lr {0.1, 0.01} × epochs {5, 10, 20, 50} × num_Dir_samples {20, 50, 100}, batch 110);
  - siatka pe: 60 konfiguracji (lr {0.01, 0.05, 0.1} × epochs {3, 5, 10, 20, 50} × batch {10, 50, 110, 200});
  - obie z `kl_term=0` i alpha z `params.yml`;
  - zwycięzca: najwyższe średnie MCC z seedów 0 i 1 na walidacji; konfiguracja nieudana przegrywa; remis rozstrzyga kolejność siatki; bez kompletu przebiegów nie ma zwycięzcy.

  Weryfikacja: testy liczności i zawartości siatek oraz wyboru na podrobionych rekordach (nieudana przegrywa, remis deterministyczny, niekompletna siatka).
- [x] 3.2 Dodać `--tune-val` w `bif/reproduce/cli.py`:
  - działa tylko dla komórek inst-samp i inst-pe Tab. 1;
  - etap 1: siatka ze `split: "val"`, źródło `val-grid`, seedy 0 i 1;
  - etap 2: zwycięzca bez `split`, źródło `val`, seedy 0..N−1;
  - honoruje `--cells`, `--seeds`, `--jobs` i `--mem-budget`, a gdy cała siatka komórki jest nieudana, loguje ostrzeżenie.

  Weryfikacja:
  - test z podmienionym `execute`, jak `test_tune_only_roznica_cells`: etap 1 ma tylko przebiegi ze `split`, etap 2 żadnego, a rekordy `base` i `grid` są nietknięte;
  - `uv run bif-reproduce --help` pokazuje opcję.
- [x] 3.3 README (sekcja IV): `--tune-val`, czyli siatki autorów, wybór na walidacji, źródło `val` w raporcie i czas pełnego strojenia. Weryfikacja: komenda z README dla jednego datasetu (np. `uv run bif-reproduce --tune-val --cells t1/xor`) uruchomiona dokładnie tak, jak zapisano.

## 4. Wskaźnik wycieku etykiety

- [x] 4.1 Moduł w `bif/reproduce` liczący `leak` i `leak_truth`:
  - wejście: S (po uśrednieniu próbek), etykiety i prawdziwe cechy (te same definicje co MCC);
  - wybór k cech przez `np.argsort` bez losowania, k = liczba prawdziwych cech instancji.

  Weryfikacja — testy na sztucznych danych:
  - wybór zgodny z prawdą daje `leak` = `leak_truth`;
  - klasy wybierające rozłączne zbiory dają maksymalny wyciek;
  - liczenie nie zmienia stanu RNG numpy ani torch.
- [x] 4.2 W `runner.run_spec` dla lokalnych komórek Tab. 1 wołać `compute_switches` i `evaluate` zamiast `run_multi_k`. Dopisać `leak` i `leak_truth` do rekordów, poza kluczem wznowienia. Weryfikacja:
  - test: rekord xor inst-samp ma oba pola;
  - referencja xor i `BIF_SLOW=1 uv run pytest tests/test_recompute_saved.py` 6/6 przechodzą.

## 5. Raport

- [x] 5.1 W `bif/reproduce/report.py` dla komórek inst-samp i inst-pe Tab. 1 dodać wiersz `val` (średnia ± std, status, konfiguracja) pod wierszem bazowym i kolumnę ze średnim wyciekiem. Bilans dostaje linię dla `val`. Komórka bez przebiegów `val` ma status BRAK, a rekord bez `leak` pokazuje „–”. Weryfikacja: testy w `tests/test_reproduce_report.py` dla raportu z rekordami `val` i bez nich; statusy pozostałych kolumn są bez zmian.

## 6. Przeliczenie, strojenie i opis wyników

- [x] 6.1 Przeliczyć bazowe komórki lokalne Syn1–6 z `--force` (`--cells t1/<ds>/inst` dla 6 datasetów), żeby dopisać wyciek. Weryfikacja: skrypt porównujący nowe rekordy z poprzednimi zgłasza 0 różnic wartości dla każdej pary (komórka, seed, k).
- [x] 6.2 Uruchomić `bif-reproduce --tune-val` dla wszystkich 12 komórek lokalnych Tab. 1. Weryfikacja: każda komórka ma rekordy `val` dla seedów 0–4 albo w logu jest ostrzeżenie, że cała siatka jest nieudana; zapisać czas serii.
- [x] 6.3 Wygenerować raport (`--report`) i dopisać do `docs/reproduction/wnioski.md` sekcję o pe vs samp: osobne konfiguracje, KL, wyciek, wyniki `val` wobec papera i wyniku bazowego, werdykt tezy C. Weryfikacja: raport ma kolumnę `val` i wyciek, a wnioski omawiają każdą z 12 komórek.
- [x] 6.4 Dopisać do REFACTOR_PROBLEMS.md różnice kodu i papera znalezione w eksploracji, z odnośnikami do commitów autorów. Weryfikacja: wpisy istnieją. Różnice:
  - `params.yml` z 2023 z jedną konfiguracją na dataset, a w 2020 osobne siatki dla `sampling_nokl` i `point_nokl`;
  - waga KL 1/batch;
  - Syn1–3 mają 11 cech zamiast 10;
  - wzór Syn3;
  - szerokość sieci ważności 200 zamiast 20;
  - etykiety Syn1–3 z argmax zamiast z losowania z Bernoulliego.
- [x] 6.5 Zaktualizować slajd o sampling vs point estimate w `presentations/2026-11-23-reprodukcja-bif/` o wyniki `val` i wyciek, i przebudować PDF (`tectonic`). Weryfikacja: kompilacja bez nowych ostrzeżeń, slajd obejrzany po wyrenderowaniu.

## 7. Bramki

- [x] 7.1 Uruchomić `uv run ruff check`, `uv run mypy`, `uv run pytest`, `uv run pre-commit run --all-files` i `BIF_SLOW=1 uv run pytest tests/test_recompute_saved.py`. Weryfikacja: wszystkie przechodzą.

## Workflow follow-up

- Zarchiwizować po `optimize-reproduce-runtime` (`/opsx:archive`), bo oba change'e dodają wymagania do capability `paper-reproduction`.
