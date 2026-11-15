# Proposal

## Why

`bif` i `bif-reproduce` ładują dla orange_skin (Syn2) model g `data/checkpoints/orange_skin_nn_LR_model0_epochs_500_acc_1.00.npy` (mapa `checkpoints` w `bif.run`; tak samo w `bif.py` autorów od commita `8e85656` z 2023-03). Ten checkpoint był trenowany na `orange_skin_mean5` (X ~ N(10,1)), gdzie wszystkie etykiety to klasa 0, stąd „acc 1.00”. Na danych Syn2 z N(0,1) zawsze przewiduje klasę 0 i ma accuracy 0.40, czyli tyle, ile wynosi udział klasy mniejszościowej.

Przełączniki BIF dla Syn2 uczą się więc na modelu g, który nic nie wie o etykiecie. Wiersze Syn2 w Tab. 1 nie mierzą BIF. Drugi plik, `..._acc_0.96.npy` (w repo od 2022, a więc z czasów, gdy powstawała Tab. 1 papera), daje na naszych danych 0.97. W eksploracji zamiana podniosła Syn2 inst-pe z 0.065 do 0.556 (bazowe hiperparametry, seedy 0–4).

Dodatkowo `featimp.main` i `train_network.test` wybierają checkpoint przez `os.listdir`, biorąc ostatni plik, którego nazwa zawiera nazwę datasetu. Dla orange_skin (2 pliki) i xor (3 pliki) wynik zależy od kolejności w systemie plików.

## What Changes

- Mapa checkpointów modelu g przenosi się z `bif.run` do osobnego modułu, wspólnego dla `bif`, `featimp.main` i `train_network.test`. Dla orange_skin wskazuje `orange_skin_nn_LR_model0_epochs_500_acc_0.96.npy`. Pozostałe wpisy się nie zmieniają.
- `featimp.main` i `train_network.test` używają tej mapy dla datasetów, które w niej są. Dla pozostałych (np. własny checkpoint użytkownika albo `adult` w porównaniach metod) zostaje dotychczasowe wyszukiwanie po nazwie.
- Test pilnujący, że checkpoint z mapy dla każdego datasetu syntetycznego osiąga na wygenerowanym zbiorze testowym accuracy zgodne z nazwą pliku (±0.05). Złapałby błąd `acc_1.00`.
- `bif-reproduce` zapisuje w każdym rekordzie nazwę pliku modelu g (`g_checkpoint`). Rekord, którego checkpoint różni się od obecnego w mapie, jest nieaktualny: nie liczy się jako wykonany przebieg i nie trafia do raportu. Rekordy sprzed tej zmiany nie mają tego pola, więc przyjmuje się dla nich mapę sprzed zmiany (różni się tylko orange_skin). Bez tego `--tune` pominąłby zwycięską konfigurację dla seedów 1–4 jako „już policzoną” na starym g, bo `hp_hash` nie zawiera checkpointu.
- Sekcja Rys. 2 raportu bierze najnowszy rekord każdego seeda, zamiast uśredniać wszystkie rekordy danego hasha. Przy przeliczeniu mieszałaby stare i nowe rozkłady.
- Plik `..._acc_1.00.npy` zostaje w `data/checkpoints/` bez zmian (artefakt z repo autorów). Jego pochodzenie opisuje wpis w REFACTOR_PROBLEMS.md.
- Przeliczenie komórek Syn2 w `bif-reproduce` (baza i `--tune`) oraz regeneracja raportu.

Poza zakresem: seedowanie numpy, BatchNorm modelu g, kodowanie etykiety w S (leak) dla orange_skin.

**Wpływ na wyniki eksperymentów:** zmienia wyniki **Tab. 1 papera, wiersze BIF dla Syn2 (orange_skin): global, inst-samp i inst-pe**, bazowe i po strojeniu, a także **Rys. 2 / Appendix C** (rozkład wag globalnych Syn2 i Σσ, czyli teza „Syn3 ma większą niepewność niż Syn2”). Pomiar z eksploracji (seedy 0–4, 2 wątki, bazowe hiperparametry):
- global: 1.000 → 1.000;
- inst-samp: 0.023 → 0.044;
- inst-pe: 0.065 → 0.556.

Stare rekordy Syn2 stają się nieaktualne (inny checkpoint), więc `bif-reproduce` przelicza tylko komórki Syn2, bez `--force`. Pozostałe datasety, Tab. 2, Tab. 4 i referencja xor zostają bez zmian. `bif-train --mode test` dla xor może teraz wybrać inny z trzech plików xor niż dotąd (dotąd wybór zależał od systemu plików).

## Capabilities

### New Capabilities

Brak.

### Modified Capabilities

- `paper-experiments`: wymaganie „Pretrenowane i własne modele g” dostaje jednoznaczne przypisanie checkpointu do datasetu i sprawdzenie, że checkpoint pasuje do danych.
- `paper-reproduction`: wymaganie „Zapis i wznawianie” dostaje checkpoint modelu g w rekordzie i zasadę, że rekordy z innym checkpointem są nieaktualne.

## Impact

- Kod: nowy moduł mapy checkpointów (`src/bif/checkpoints.py`), `src/bif/run.py` (import mapy), `src/bif/featimp.py` (`main`), `src/bif/train_network.py` (`test`), `src/bif/reproduce/runner.py`, `store.py`, `results.py` i `report.py` (pole `g_checkpoint`, filtr aktualności, Rys. 2).
- Testy: nowy test zgodności checkpointów z danymi; referencja xor bez zmian.
- Dokumentacja: REFACTOR_PROBLEMS.md; regenerowany `docs/reproduction/bif-paper-results.md`.
- Dane: `outputs/reproduction/results.jsonl` dostaje nowe rekordy Syn2 z polem `g_checkpoint`. Stare zostają w pliku jako historia, ale raport i wznawianie je pomijają.
