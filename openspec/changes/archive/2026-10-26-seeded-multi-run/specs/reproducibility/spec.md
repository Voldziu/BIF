# Spec Delta

## ADDED Requirements

### Requirement: Seria przebiegów
`bif --runs_num N` (domyślnie 1) SHALL wykonać N przebiegów w jednym procesie z seedami `s, s+1, …, s+N-1`, gdzie `s` to `--seed`, a gdy go nie podano i N > 1, `s = 0`. Przy N = 1 seed MUST pozostać taki, jak podano (także brak seeda).

#### Scenario: Pięć przebiegów od seeda 0
- **WHEN** użytkownik uruchamia `uv run bif --dataset xor --runs_num 5 --seed 0`
- **THEN** wykonuje się 5 przebiegów z seedami 0..4, a pierwszy daje MCC 0.3476388888888889

#### Scenario: Seria bez seeda
- **WHEN** użytkownik uruchamia `uv run bif --dataset xor --runs_num 3`
- **THEN** przebiegi używają seedów 0, 1, 2

### Requirement: Podsumowanie serii
Po serii z N > 1 komenda SHALL zalogować na `INFO` linię `<metryka> over N runs (seeds a..b): mean ± std [wartości]`, gdzie metryka to `mcc` dla datasetów syntetycznych i `accuracy` dla rzeczywistych, a odchylenie standardowe liczone jest z `ddof=1`.

#### Scenario: Linia podsumowania
- **WHEN** zakończy się seria `--runs_num 2 --seed 0` dla xor
- **THEN** log zawiera linię zaczynającą się od `mcc over 2 runs (seeds 0..1):`

### Requirement: Seed w nazwach artefaktów
Przy ustawionym seedzie nazwy checkpointów przełączników i rankingów globalnych MUST kończyć się sufiksem `_seed_N` przed rozszerzeniem, tak by przebiegi z różnymi seedami się nie nadpisywały. Bez seeda nazwy SHALL pozostać takie jak w kodzie papera.

#### Scenario: Różne seedy
- **WHEN** seria zapisuje przełączniki dla seedów 0 i 1
- **THEN** w `outputs/checkpoints_bif/` istnieją osobne pliki kończące się `_seed_0.pt` i `_seed_1.pt`

#### Scenario: Bez seeda
- **WHEN** pojedynczy przebieg działa bez `--seed`
- **THEN** nazwy plików nie zawierają sufiksu `_seed_`

### Requirement: Seed w wierszach wyników
Każdy wiersz dopisywany do CSV wyników w `outputs/results/` MUST kończyć się kolumną z seedem przebiegu albo `-`, gdy seed nie był ustawiony.

#### Scenario: Wiersz z seedem
- **WHEN** przebieg xor z `--seed 7` dopisuje wynik do `grad_results_xor.csv`
- **THEN** ostatnia kolumna tego wiersza to `7`
