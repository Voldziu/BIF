# Proposal

> Zmiana zrealizowana retrospektywnie na gałęzi `refactor` (commity `bce27de`, `ebcb5fa`, `bdce18c`, 2026-10-26 – 2026-10-27).
> Szczegóły: `REFACTOR_PROBLEMS.md`, sekcja „Niezgodności ze współczesnym numpy/torch”.

## Why

Przy serii eksperymentów z papera dwa przypadki nie działały na współczesnym stosie (numpy 2.x, torch 2.x, maszyna bez CUDA): lokalne wyjaśnienia dla syn4/syn5 padały na budowie nierównej tablicy cech prawdziwych, a `bif-mnist` nie wczytywał dostarczonego klasyfikatora zapisanego na CUDA.

## What Changes

- Tablica cech istotnych per próbka jest liczbowa, gdy dane są jednorodne (syn6, zawsze 5 cech), i jednowymiarową tablicą obiektów tylko gdy dane są nierówne (syn4/syn5: 2 lub 4 cechy) – jak w starym numpy.
- Klasyfikator oceny post hoc MNIST wczytywany z mapowaniem na CPU (na maszynach z CUDA bez zmian).
- Ignorowanie w git ręcznie pobieranych danych credit i covtype.
- Testy: syn4 i syn6 w trybie lokalnym, `bif-mnist` na CPU (pomijany bez danych MNIST), helper tablic nierównych.

## Capabilities

### New Capabilities
<!-- brak -->

### Modified Capabilities
- `paper-experiments`: eksperymenty z papera działają na numpy 2.x / torch 2.x i bez GPU.
- `code-quality`: testy regresji dla syn4/syn6 i MNIST na CPU.

## Impact

- `src/bif/evaluation_metrics.py` (helper `ragged_array`, gałąź `syn` w `binary_classification_metrics`), `src/bif/featimp.py` (`test_get_switches`), `src/bif/mnist/mnist_posthoc_accuracy_eval.py`.
- `tests/test_smoke.py`, `tests/test_ragged_array.py`, `.gitignore`.
- Wynik xor z seedem 0 bez zmian.
