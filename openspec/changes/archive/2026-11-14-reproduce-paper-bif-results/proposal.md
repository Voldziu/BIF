# Proposal

## Why

Celem pracy jest odtworzenie wyników papera BIF (arXiv:2010.13872v2, rozdz. 5). Dziś można uruchomić pojedyncze przebiegi `bif` i `bif-mnist`, ale nie da się powtarzalnie wyliczyć wierszy BIF z tabel i porównać ich z liczbami z papera. Przeszkody:

- `params.yml` ustala jeden wariant na dataset.
- Część wariantów nie ma hiperparametrów.
- Wyniki trafiają tylko do logu i CSV bez nagłówka.
- Nie ma kryterium zgodności.

Smoke test pokazuje też, że xor z `--seed 0` daje MCC 0.348, a paper raportuje 1.0. Trzeba to sprawdzić systematycznie, a nie pojedynczym przebiegiem.

## What Changes

- Nowa komenda `bif-reproduce`. Uruchamia macierz komórek BIF z rozdz. 5 papera, po 5 seedów na komórkę, i zapisuje surowe wyniki do `outputs/reproduction/` w formacie, który pozwala wznowić przerwaną serię.
  - Tab. 1 i Tab. 3: Syn1–3 w wariantach global, inst-samp i inst-pe; Syn4–6 w wariantach inst-samp i inst-pe (MCC).
  - Tab. 2 i Tab. 5: adult i credit, tryby local i global, k = 1, 3, 5 (accuracy). Tryb local w dwóch wariantach: z `params.yml` (sampling + KL) i według Appendix B.1 papera (point estimate bez KL).
  - Tab. 4 i Rys. 3 (lewa część): MNIST 3 vs 8, k = 1..5.
  - Rys. 2 i Appendix C, informacyjnie: średnia i odchylenie rozkładu Dirichleta wag globalnych dla Syn1–3.
- Wartości referencyjne z papera (średnie i σ) zapisane w pliku danych w pakiecie.
- Kryterium zgodności: tolerancja = max(2·σ papera, próg). Progi: 0.02 dla MCC, 1 pp dla accuracy, 0.01 dla MNIST. Statusy: ZGODNE, LEPSZE, ROZNICA.
- Brakujące warianty używają bazowych hiperparametrów datasetu z `params.yml`; zmieniane są tylko `switch_nn`, `point_estimate` i `kl_term`. Komórki ze statusem ROZNICA można dostroić małym gridem (lr × alpha × epochs, 1 seed), a najlepszą konfigurację uruchomić ponownie na 5 seedach. Raport oznacza każdą komórkę jako „bazowe” albo „po strojeniu”.
- Raport markdown w repo (`docs/reproduction/`) z tabelami w układzie papera: nasza średnia ± std, wartość z papera ± σ, status i źródło hiperparametrów.
- Minimalne refaktory bez zmiany obliczeń:
  - `bif.run`: budowanie argumentów bez `sys.argv`; jedno wyznaczenie przełączników testowane dla wielu k.
  - `bif-mnist`: zwracanie listy dokładności zamiast samego logowania.
- README: przygotowanie danych credit z OpenML (dataset 1597) jako alternatywa dla blokowanego Dropboxa.
- Poza zakresem: metody porównawcze (L2X, INVASE, SHAP, LIME), intrusion, Diabetes (rozdz. 5.3) i trade-offy z Appendix D–E.

- Wartość referencyjna xor `--seed 0` staje się wartością per maszyna. Na MacBooku M5 Pro test daje 0.35008333333333336, a nie 0.3476388888888889, także na niezmienionym kodzie. Wynik zależy też od liczby wątków torch (0.350–0.355). Referencje trafiają do pliku w repo z odciskiem środowiska. Na nieznanej maszynie test jest pomijany z instrukcją dopisania.

**Wpływ na wyniki eksperymentów:** zmiana nie zmienia algorytmu, domyślnych hiperparametrów ani kolejności zużycia RNG w `bif` i `bif-mnist`. Na danej maszynie i przy danej liczbie wątków wynik xor `--seed 0` MUST pozostać taki sam przed i po zmianie. Sprawdzono to na MacBooku M5 Pro: 0.35008333333333336 przed i po refaktorze `bif.run`. Zmiana generuje nowe, nasze wyniki dla Tab. 1–5, Rys. 2 i Rys. 3 (lewa część) i zestawia je z liczbami z papera. Wartości w samym paperze się nie zmieniają.

## Capabilities

### New Capabilities
- `paper-reproduction`: uruchamianie macierzy komórek BIF z papera na wielu seedach, wartości referencyjne papera, kryterium zgodności, strojenie odstających komórek i raport porównawczy.

### Modified Capabilities
- `paper-experiments`: wymaganie „Datasety rzeczywiste” dostaje udokumentowane źródło credit z OpenML (dataset 1597, konwersja do `data/Kaggle_Credit/creditcard.csv`).
- `reproducibility`: wymaganie „Niezmienność obliczeń” przechodzi z jednej stałej wartości referencyjnej na wartości per odcisk środowiska (system, procesor, torch, liczba wątków).

## Impact

- Nowy kod: `src/bif/reproduce/` (macierz komórek, runner, kryterium, raport, wartości referencyjne) i wpis `bif-reproduce` w `[project.scripts]` w `pyproject.toml`.
- Modyfikacje bez zmiany wyników: `src/bif/run.py` (budowa argumentów, ewaluacja wielu k) i `src/bif/mnist/switch_mnist_featimp.py` (zwracanie dokładności).
- Nowy plik w repo: `docs/reproduction/bif-paper-results.md` (raport). Surowe wyniki trafiają do `outputs/reproduction/` (gitignored).
- Testy: nowe testy jednostkowe kryterium i macierzy oraz krótki test runnera. Istniejący smoke test xor bez zmian.
- Zależności: bez nowych. Credit z parquet konwertuje się jednorazowo przez `uv run --with pyarrow` (opis w README).
- Koszt obliczeń: kilka godzin CPU dla pełnej macierzy (ok. 150 przebiegów treningu przełączników i 5 przebiegów MNIST). Grid jest uruchamiany tylko na żądanie.
