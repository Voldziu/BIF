# Proposal

## Why

Na MacBooku M5 Pro (18 rdzeni, 24 GB RAM) `bif-reproduce --tune` z domyślnymi 9 procesami ugrzązł w braku pamięci:
- 11 GB swapu;
- `kernel_task` na ok. 280% CPU;
- 65% rdzeni bezczynnych;
- 3 z 50 grup w 29 minut.

Wcześniej jeden proces został zabity, co unieważniło 50 grup (`BrokenProcessPool`), najpewniej przez brak pamięci. Pełna macierz bazowa trwała 75 minut zamiast szacowanych kilkudziesięciu.

Źródło problemu: przy samplingu sieć g liczy się na `batch × num_Dir_samples` wierszach naraz (credit i adult 500k, syn6 750k, nonlinear_additive 1M). Każdy taki proces potrzebuje kilku GB RAM, a runner uruchamia procesy bez względu na pamięć. Do tego kod z papera liczy gradient wag zamrożonego modelu g po wszystkich wierszach, a potem mnoży go przez 0.

## What Changes

- **Harmonogram z budżetem pamięci w `bif-reproduce`.**
  - Runner szacuje szczytowe zużycie RAM każdej grupy z jej hiperparametrów (wiersze sieci g × szerokość warstw).
  - Grupy startują tylko wtedy, gdy suma szacunków uruchomionych grup mieści się w budżecie `--mem-budget` (domyślnie 70% fizycznego RAM).
  - Lekkie grupy (xor, warianty pe, MNIST) idą szeroko, ciężkie z ograniczeniem. Grupa większa niż budżet rusza sama.
- **Kolejność od najcięższych grup (LPT).** Skraca „ogon” serii, w którym pracuje 1–2 procesy.
- **Świeży proces na każdą grupę** (`max_tasks_per_child=1`). Pamięć wraca do systemu po każdej grupie, a pomiar szczytowego RSS dotyczy jednej grupy.
- **Pomiar.** Każdy rekord JSONL dostaje czas trwania grupy i jej szczytowy RSS. Pomiary kalibrują stałą w szacunku pamięci.
- **Zamrożenie wag fc1, fc2 i fc4 modelu g przez `requires_grad=False`** zamiast hooków zerujących gradient (`--set_hooks 1` w `featimp.train_switches`). Autograd pomija wtedy gradient wag. Parametry BatchNorm dalej się uczą, jak w kodzie papera.

**Wpływ na wyniki eksperymentów:** brak, i to jest wymóg tej zmiany. Harmonogram i pomiar nie dotykają obliczeń. Zamrożenie zmienia sposób liczenia, ale MUST dawać bit w bit te same wartości:
- referencja xor `--seed 0` dla bieżącej maszyny w `tests/reference_values.json`;
- ponowne przeliczenie wybranych przebiegów z `outputs/reproduction/results.jsonl`.

Gdyby zamrożenie zmieniło choć jeden bit, zostaje wycofane, a reszta zmiany zostaje. Dotyczy to wszystkich tabel z rozdz. 5 papera liczonych przez `bif` i `bif-reproduce` (Tab. 1, 2, 4, Rys. 2), wyłącznie jako zmiana czasu i pamięci.

Poza zakresem:
- liczenie próbek Dirichleta w kawałkach: zmienia statystyki BatchNorm, a więc wyniki;
- mniejsza liczba próbek;
- GPU;
- zmiana liczby wątków na proces.

## Capabilities

### New Capabilities
<!-- brak -->

### Modified Capabilities
- `paper-reproduction`: nowe wymagania „Budżet pamięci”, „Kolejność od najcięższych grup” i „Pomiar czasu i pamięci grupy”. Capability powstaje w change'u `reproduce-paper-bif-results`, więc ten change MUST zostać zarchiwizowany po nim.

## Impact

- Kod:
  - `src/bif/reproduce/runner.py`: harmonogram, budżet, kolejność, `max_tasks_per_child`, pomiar;
  - `src/bif/reproduce/cli.py`: `--mem-budget`;
  - `src/bif/reproduce/cells.py` albo nowy moduł: szacunek pamięci grupy;
  - `src/bif/featimp.py`: zamrożenie w `train_switches`.
- Testy:
  - jednostkowe dla szacunku i harmonogramu (z podmienionym workerem);
  - bit-identyczność zamrożenia (referencja xor plus przeliczenie rekordów z JSONL dla każdego rodzaju komórki);
  - istniejący test `--jobs 1` == `--jobs 4`.
- Dokumentacja: README (sekcja reprodukcji: `--mem-budget`, zalecenia dla 24 GB RAM, zmierzone czasy) i REFACTOR_PROBLEMS.md (hooki zerujące gradient w kodzie z papera).
- Zależności: bez nowych.
- Kolejność archiwizacji: po `reproduce-paper-bif-results`.
