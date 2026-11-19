# Proposal

## Why

Na MacBooku M5 Pro (18 rdzeni, 24 GB RAM) `bif-reproduce --tune` z domyślnymi 9 procesami ugrzązł w braku pamięci:
- 11 GB swapu;
- `kernel_task` na ok. 280% CPU;
- 65% rdzeni bezczynnych;
- 3 z 50 grup w 29 minut.

Wcześniej jeden proces został zabity, co unieważniło 50 grup (`BrokenProcessPool`), najpewniej przez brak pamięci. Pełna macierz bazowa trwała 75 minut zamiast szacowanych kilkudziesięciu.

Źródło problemu: przy samplingu sieć g liczy się na `batch × num_Dir_samples` wierszach naraz (credit i adult 500k, syn6 750k, nonlinear_additive 1M). Każdy taki proces potrzebuje kilku GB RAM, a runner uruchamia procesy bez względu na pamięć. Do tego kod z papera liczy gradient wag zamrożonego modelu g po wszystkich wierszach, a potem mnoży go przez 0. W teście przepuszcza też `n_test × num_Dir_samples` wierszy przez g, choć jego wyjście odrzuca, i trzyma przy tym graf autogradu, choć backward nie jest wołany.

## What Changes

- **Harmonogram z budżetem pamięci w `bif-reproduce`.**
  - Runner szacuje szczytowe zużycie RAM każdej grupy z jej hiperparametrów (wiersze sieci g × szerokość warstw).
  - Grupy startują tylko wtedy, gdy suma szacunków uruchomionych grup mieści się w budżecie `--mem-budget` (domyślnie 70% fizycznego RAM).
  - Lekkie grupy (xor, warianty pe, MNIST) idą szeroko, ciężkie z ograniczeniem. Grupa większa niż budżet rusza sama.
- **Kolejność od najcięższych grup (LPT).** Skraca „ogon” serii, w którym pracuje 1–2 procesy.
- **Świeży proces na każdą grupę** (osobny executor z jednym procesem na grupę). Pamięć wraca do systemu po każdej grupie, a pomiar szczytowego RSS dotyczy jednej grupy.
- **Pomiar.** Każdy rekord JSONL dostaje czas trwania grupy i jej szczytowy RSS. Pomiary kalibrują stałą w szacunku pamięci.
- **Zamrożenie wag fc1, fc2 i fc4 modelu g przez `requires_grad=False`** zamiast hooków zerujących gradient (`--set_hooks 1` w `featimp.train_switches`). Autograd pomija wtedy gradient wag. Parametry BatchNorm dalej się uczą, jak w kodzie papera.
- **`torch.no_grad()` w przejściu testowym `featimp.test_get_switches`.** Test potrzebuje tylko S (do rankingu cech), a kod z papera trzymał graf autogradu z aktywacjami g po wszystkich `n_test × num_Dir_samples` wierszach. To przejście wyznacza szczyt pamięci komórek z próbkowaniem (poza credit). Po ponownym pomiarze stała K_TEST w szacunku pamięci spada z 4,4 do 3,4, a szczyt tych komórek o 14–17% (adult local-params: 13 064 → 10 997 MB).
- **W teście samo S, bez warstw g.** S (sieć ważności i próbki Gamma) powstaje przed g, a test wyjście g odrzucał. Wyliczenie S wydzielono z `Model_switchlearning.forward` do metody `importance`, którą wołają `forward` (trening bez zmian) i `featimp.test_get_switches`. Test nie alokuje już aktywacji g po `n_test × num_Dir_samples` wierszach, tylko kilka tensorów `n_test × num_Dir_samples × d` (d ≤ 29 cech). Szczyt komórek z próbkowaniem spada o 48–70%, poza credit, który ma szczyt w treningu (adult local-params: 10 997 → 3 285 MB). Stała K_TEST spada z 3,4 do 0,3.

**Wpływ na wyniki eksperymentów:** brak, i to jest wymóg tej zmiany. Harmonogram i pomiar nie dotykają obliczeń. Zamrożenie, `torch.no_grad()` i samo S w teście zmieniają sposób liczenia, ale MUST dawać bit w bit te same wartości:
- referencja xor `--seed 0` dla bieżącej maszyny w `tests/reference_values.json`;
- ponowne przeliczenie wybranych przebiegów z `outputs/reproduction/results.jsonl`.

Gdyby zamrożenie, `torch.no_grad()` albo samo S w teście zmieniło choć jeden bit, ta optymalizacja zostaje wycofana, a reszta zmiany zostaje. Dotyczy to wszystkich tabel z rozdz. 5 papera liczonych przez `bif` i `bif-reproduce` (Tab. 1, 2, 4, Rys. 2), wyłącznie jako zmiana czasu i pamięci.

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
  - `src/bif/reproduce/runner.py`: harmonogram, budżet, kolejność, świeży proces na grupę, pomiar;
  - `src/bif/reproduce/cli.py`: `--mem-budget`;
  - `src/bif/reproduce/cells.py` albo nowy moduł: szacunek pamięci grupy;
  - `src/bif/featimp.py`: zamrożenie w `train_switches` oraz `torch.no_grad()` i samo S w `test_get_switches`;
  - `src/bif/models/switch_MLP.py`: metoda `Model_switchlearning.importance` (S bez warstw g), wołana przez `forward` i przez test.
- Testy:
  - jednostkowe dla szacunku i harmonogramu (z podmienionym workerem);
  - bit-identyczność zamrożenia, `torch.no_grad()` i samego S w teście (referencja xor plus przeliczenie rekordów z JSONL dla każdego rodzaju komórki);
  - istniejący test `--jobs 1` == `--jobs 4`.
- Dokumentacja: README (sekcja reprodukcji: `--mem-budget`, zalecenia dla 24 GB RAM, zmierzone czasy) i REFACTOR_PROBLEMS.md (hooki zerujące gradient oraz test bez `torch.no_grad()`, liczący g na darmo, w kodzie z papera).
- Zależności: bez nowych.
- Kolejność archiwizacji: po `reproduce-paper-bif-results`.
