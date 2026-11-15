# Proposal

## Why

Wiersze global Tab. 2 (adult, credit) mają status ROZNICA także po strojeniu. Z samego raportu nie wiadomo jednak, czy to wina BIF (zły ranking cech), czy protokołu ewaluacji. W kodzie protokół wygląda tak: model g w trybie train (BatchNorm na statystykach zbioru testowego), cechy spoza top-k zastąpione średnią ze zbioru testowego.

W eksploracji policzono wyczerpująco górną granicę, czyli najlepsze accuracy osiągalne przez dowolny zbiór k cech w tym protokole:
- adult: 0.776, 0.829 i 0.838 dla k = 1, 3, 5;
- credit: 0.945, 0.963 i 0.967.

Dla k = 1 paper podaje więcej niż granica (adult 0.782, credit 0.961). Tej liczby nie da się więc osiągnąć żadnym wyborem cech w protokole z kodu. Dla k = 3 i 5 jest osiągalna, a różnica to kwestia rankingu BIF (np. nasz adult k = 1 ma 0.645 przy granicy 0.776).

Raport powinien to pokazywać, żeby ROZNICA dla k = 1 nie była czytana jako błąd BIF.

## What Changes

- Nowa opcja `bif-reproduce --oracle`. Liczy dla adult i credit, k = 1, 3, 5, dokładną górną granicę accuracy wariantu global: przegląd wszystkich zbiorów k cech w tym samym protokole co ewaluacja `bif`. Zapisuje ją do `outputs/reproduction/oracle.json` razem z najlepszym zbiorem cech, nazwą pliku modelu g i liczbą przykładów testowych. Granica nie zależy od seeda i nie zużywa RNG. Liczenie trwa ok. 45 s.
- Raport dostaje informacyjną sekcję pod Tab. 2: dla każdej pary (dataset, k) granicę, najlepszy zbiór cech, wartość papera, nasz wynik global (bazowy i po strojeniu) i oznaczenie, gdy paper przekracza granicę. Bez pliku `oracle.json` sekcja mówi, jak go policzyć.
- Granica liczona dla innego modelu g niż obecny w mapie jest pomijana w raporcie, tak jak nieaktualne rekordy wyników.
- Statusy komórek i kryterium zgodności bez zmian.

Poza zakresem: granica dla wariantów local (wybór cech per instancja czyni ją trywialną), zmiana protokołu ewaluacji (BatchNorm w trybie eval, inne uzupełnianie), Tab. 1.

**Wpływ na wyniki eksperymentów:** brak. Żadna metryka komórki ani status się nie zmienia; dochodzi tylko informacyjna sekcja do raportu przy Tab. 2 (wiersze BIF global dla adult i credit). Referencja xor bez zmian.

## Capabilities

### New Capabilities

Brak.

### Modified Capabilities

- `paper-reproduction`: nowe wymaganie o informacyjnej górnej granicy accuracy wariantu global dla Tab. 2 (liczenie na żądanie i sekcja raportu).

## Impact

- Kod: nowy moduł `src/bif/reproduce/oracle.py`; `cli.py` (opcja `--oracle`), `report.py` (sekcja).
- Testy: zgodność accuracy z `featimp.test_pruned` dla wybranych zbiorów cech; maksimum z przeglądu na małym przykładzie; sekcja raportu (z plikiem, bez pliku, z nieaktualnym modelem g).
- Dane: nowy plik `outputs/reproduction/oracle.json` (gitignored); regenerowany `docs/reproduction/bif-paper-results.md` i README (sekcja reprodukcji).
- Wymaga lokalnego `data/Kaggle_Credit/creditcard.csv`, tak jak komórki credit.
