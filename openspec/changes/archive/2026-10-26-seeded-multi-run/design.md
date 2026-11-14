# Design

## Context

Dane syntetyczne są generowane z ustalonym seedem numpy wewnątrz generatorów, a model g to stały checkpoint z `data/checkpoints/` (przy `--train_model 0`), więc zmienność między przebiegami pochodzi wyłącznie z torcha (inicjalizacja i trening przełączników).

## Goals / Non-Goals

**Goals:**
- Serie przebiegów z różnymi seedami bez nadpisywania artefaktów i z podsumowaniem statystycznym.

**Non-Goals:**
- Zmiana algorytmu, hiperparametrów lub kolejności zużycia RNG.
- Zmiana nazw istniejących plików bez seeda; obsługa serii w `bif-train` / `bif-mnist` (dla MNIST seria to pętla shella po `--seed`).

## Decisions

- **`main()` parsuje argumenty raz** i dla każdego `i` woła `run_once` na kopii `args` z `seed = s + i`; `run_once` to dawne ciało `main()` z `set_seed` na początku i zwraca metrykę albo `None` (wczesne zakończenie, np. `--test_switches 0`).
- **Przy `runs_num == 1` seed pozostaje taki, jak podano** (także `None`) – zgodność wsteczna.
- **Odchylenie standardowe z `ddof=1`.**
- **`seed_suffix(args)`** – `_seed_{seed}` lub pusty napis, dodawany tuż przed `.pt` w nazwie rankingu globalnego, obu checkpointów przełączników, domyślnej ścieżce w `test_get_switches` i ścieżce zapasowej rankingu w `run`.
- **Seed jako ostatnia kolumna CSV** – stare wiersze bez tej kolumny zostają w plikach.

## Risks / Trade-offs

- Pliki CSV mogą mieszać wiersze ze starą i nową liczbą kolumn; analiza musi to uwzględniać.
