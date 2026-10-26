# BIF – `--runs_num`, seed w wynikach, seria eksperymentów

Data: 2026-10-26 · Gałąź: `refactor`

## Cel

Uruchamiać serie przebiegów z wieloma seedami tak, żeby wyniki jednego przebiegu nie nadpisywały wyników innego, a wiersze wyników dało się przypisać do seeda.

## Ograniczenia

- Bez `--seed` i przy `--runs_num 1` (nowa wartość domyślna) zachowanie `bif` jest identyczne jak dziś: te same nazwy plików, ten sam wynik (xor `--seed 0` → mcc 0.3476388888888889).
- Algorytm, hiperparametry i kolejność zużycia RNG bez zmian. Zmiany dotyczą wyłącznie pętli wokół przebiegu, nazw plików i wiersza CSV.
- Poza zakresem: `featimp.py` jako samodzielny skrypt (ma własny parser i własny `--runs_num`), `bif-train`, `bif-mnist`, seedowanie generatorów danych, zmiana nazw istniejących plików.

## `--runs_num` w `bif.run`

- Domyślna wartość spada z 5 na 1.
- `main()` parsuje argumenty raz i dla `i in range(runs_num)` woła `run_once(args)` na kopii argumentów z `seed = s + i`, gdzie `s = --seed`, a gdy go brak i `runs_num > 1`, `s = 0`. Przy `runs_num == 1` seed pozostaje taki, jak podano (także `None`).
- `run_once(args) -> float | None` to dotychczasowe ciało `main()` (z `set_seed(args.seed)` na początku); zwraca metrykę (mcc dla datasetów syntetycznych, dokładność dla rzeczywistych) albo `None`, gdy przebieg kończy się wcześniej (`--test_switches 0`).
- Po pętli, dla `runs_num > 1`, do logu (INFO) trafia linia `<mcc|accuracy> over N runs (seeds a..b): mean ± std [wartości]` (średnia i odchylenie z `ddof=1`).
- Dane syntetyczne generują się z seedem numpy wewnątrz generatorów, więc zmienność między przebiegami pochodzi z torcha (inicjalizacja i trening przełączników). Model g to stały plik z `data/checkpoints/` (przy `--train_model 0`).

## Seed w nazwach plików i w CSV

- `seed_suffix(args) -> str` w `bif/featimp.py`: `f"_seed_{seed}"` dla ustawionego seeda, `""` dla `None`.
- Sufiks dodawany tuż przed `.pt` w nazwach: rankingu globalnego i dwóch checkpointów przełączników w `train_switches`, domyślnej ścieżki w `test_get_switches` oraz ścieżki zapasowej rankingu globalnego w `bif/run.py`.
- `write_to_csv` dopisuje seed jako ostatnią kolumnę (`-`, gdy `None`). Stare wiersze bez tej kolumny zostają.

## Seria

Jednorazowe uruchomienie (bez nowych plików w repo), parametry z `params.yml`, gotowe checkpointy modelu g:

- `uv run bif --dataset <ds> --runs_num 5 --seed 0` dla `ds` ∈ xor, orange_skin, subtract, nonlinear_additive, syn4, syn5,
- `uv run bif-mnist --seed 0..4` w pętli shella (wynik: `accuracies: [...]` dla k = 1..5 z logu; `bif-mnist` nic poza logiem nie zapisuje).

Na końcu tabela średnia ± odchylenie per dataset (z wierszy CSV z kolumną seed) i per k dla MNIST.

## Testy

`tests/test_smoke.py` zyskuje dwa testy: pojedynczy lekki przebieg z `--seed 7` (nazwa checkpointu z `_seed_7`, ostatnia kolumna CSV równa `7`) oraz xor z `--runs_num 2 --seed 0` (pierwsza linia `mcc:` = 0.3476388888888889, linia podsumowania, pliki `_seed_0` i `_seed_1`).
