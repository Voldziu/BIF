# Proposal

> Zmiana zrealizowana retrospektywnie na gałęzi `refactor` (commity `e9baf56`…`592668f`, 2026-10-26).
> Pierwotne dokumenty: `docs/superpowers/specs/2026-10-26-bif-runs-design.md`, `docs/superpowers/plans/2026-10-26-bif-runs.md`.

## Why

Wyniki w paperze to średnie ± odchylenie z wielu przebiegów. Bez seeda w nazwach plików kolejne przebiegi nadpisywały swoje checkpointy przełączników i rankingi, a wierszy CSV nie dało się przypisać do seeda. Argument `--runs_num` istniał w `bif.run` (domyślnie 5), ale nie był używany.

## What Changes

- `bif --runs_num N` (nowe domyślne 1) wykonuje N przebiegów w jednym procesie z seedami `s..s+N-1` (`s = --seed`, domyślnie 0 gdy N > 1) i loguje linię podsumowania `<mcc|accuracy> over N runs (seeds a..b): mean ± std [wartości]`.
- Checkpointy przełączników i rankingi dostają sufiks `_seed_N` przy ustawionym seedzie.
- Każdy wiersz CSV wyników kończy się seedem (`-` bez seeda).
- Bez `--seed` i przy `--runs_num 1` zachowanie identyczne jak wcześniej (te same nazwy plików, ten sam wynik).
- Nowe testy dymne: pojedynczy lekki przebieg z `--seed 7` i xor z `--runs_num 2 --seed 0`.

## Capabilities

### New Capabilities
<!-- brak -->

### Modified Capabilities
- `reproducibility`: serie przebiegów z wieloma seedami i identyfikowalność wyników po seedzie.
- `code-quality`: dochodzą testy serii przebiegów i seeda w nazwach plików.

## Impact

- `src/bif/run.py` (`main` → pętla nad `run_once`, `write_to_csv`), `src/bif/featimp.py` (`seed_suffix`, nazwy plików w `train_switches` / `test_get_switches`).
- `tests/test_smoke.py`, README.
- Poza zakresem: `featimp.py` jako skrypt (własne `--runs_num`), `bif-train`, `bif-mnist`, seedowanie generatorów danych.
